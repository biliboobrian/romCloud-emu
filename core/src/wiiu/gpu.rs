//! Puce graphique : registres, paquets PM4, surfaces et textures en cache, dessins.
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use super::gfx::{self, pipes, Hw, SurfTex, TexRef};
use super::latte::wgsl::{self, Layout, Link};
use super::latte::{self, isa, Binds, Ctx, Shader, ONES};
use super::mem::Mem;
use super::raster::{self, Blend, Draw, Flat, Input, State, StencilSide, Target, Tri, Vertex};
use super::tex::{self, Bound, Desc, Sampler, Texture};
use super::tile;
use crate::jit::MixMap;

pub const REGS: u32 = 0x8000;

/// Surface de dessin gardée chez l'hôte.
pub struct Surf {
    pub base: u32,
    pub l: tile::Layout,
    pub slice: u32,
    pub size: u32,
    pub t: Arc<Target>,
    pub dirty: bool,
    pub version: u64,
    /// Texture du processeur graphique, et copie à jour : 0 celle de l'hôte (`t`), 1 la texture, 2 les deux.
    pub g: Option<Arc<SurfTex>>,
    pub loc: u8,
}
struct TexEntry {
    tex: Arc<Texture>,
    /// Plages de mémoire lues (`Desc::range`), gardées : les recalculer coûtait 10 % du temps.
    range: Arc<[(u32, u32)]>,
    hash: u64,
    stale: bool,
    frame: u64,
    /// Surface dont elle vient, et version.
    from: Option<(usize, u64)>,
}

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub draws: u64,
    pub verts: u64,
    pub tris: u64,
    pub pixels: u64,
    pub decoded: u64,
    pub flushes: u64,
    pub t_raster: f64,
    pub t_vertex: f64,
    pub t_tex: f64,
    /// Dessins faits par le processeur graphique, et rendus au dessin logiciel.
    pub hw_draws: u64,
    pub fallbacks: u64,
}

pub struct Gpu {
    pub regs: Vec<u32>,
    contexts: HashMap<u32, Vec<u32>>,
    context: u32,
    pub surfs: Vec<Surf>,
    textures: MixMap<Desc, TexEntry>,
    pub shaders: Mutex<latte::Cache>,
    queue: Vec<Draw>,
    ctx: Box<Ctx>,
    pool: raster::Pool,
    pub frame: u64,
    version: u64,
    pub stats: Stats,
    pub log: Vec<String>,
    index_type: u32,
    instances: u32,
    /// Dessin par le processeur graphique (None : tout au dessin logiciel).
    pub hw: Option<Box<Hw>>,
    plan: Option<HwPlan>,
    /// Essais (WIIU_GPU_LOG) : raison des relectures.
    debug: bool,
    pub why: &'static str,
    layouts: MixMap<u64, Result<Arc<Layout>, String>>,
    /// Version des registres lus par `state`, et de la liste des surfaces : tant qu'elles ne bougent pas, l'état
    /// du dessin précédent est repris.
    state_gen: u64,
    surfs_gen: u64,
    last: Option<Last>,
    /// Nuanceurs et lectures d'attributs déjà vus, par adresse et taille : repris si les octets sont les mêmes.
    seen: MixMap<(u32, u32), (Vec<u8>, Arc<Shader>)>,
    fetches: MixMap<(u32, u32), FetchEntry>,
    /// Rang de chaque indice dans le dessin en cours (marque du dessin, rang).
    ranks: Vec<(u32, u32)>,
    mark: u32,
    scratch: Scratch,
}

/// Listes reprises d'un dessin à l'autre (des centaines de petits dessins par image : sans elles, les
/// allocations prenaient un dixième du temps).
#[derive(Default)]
struct Scratch {
    idx: Vec<u32>,
    order: Vec<u32>,
    ind: Vec<u32>,
    pos: Vec<[f32; 4]>,
    params: Vec<[f32; 4]>,
    verts: Vec<Vertex>,
    tris: Vec<Flat>,
    codes: Vec<u32>,
    words: Vec<u32>,
    tri: Vec<u32>,
    uni: Vec<u32>,
    binds: Vec<Binds>,
}
/// La liste gardée, vidée.
fn reuse<T>(v: &mut Vec<T>) -> Vec<T> {
    let mut v = std::mem::take(v);
    v.clear();
    v
}

type FetchOps = Arc<Vec<(isa::Vtx, u32, u32)>>;
struct FetchEntry {
    code: Vec<u8>,
    sem: [u32; 32],
    ops: FetchOps,
}

/// État du dernier dessin confié au processeur graphique.
struct Last {
    gens: (u64, u64),
    st: Arc<State>,
    ci: Vec<usize>,
    di: Option<usize>,
    zdirty: bool,
    fixed: Arc<PlanFixed>,
}

/// Partie d'un plan qui ne dépend que de l'état.
struct PlanFixed {
    key: pipes::Key,
    lay: Arc<Layout>,
    pipe: wgpu::RenderPipeline,
    /// Programme définitif (sinon : le général, en attendant celui des réglages figés).
    fin: bool,
    sref: u32,
    dims: (u32, u32),
}

/// Dessin préparé pour le processeur graphique.
struct HwPlan {
    colors: Vec<Arc<SurfTex>>,
    depth: Option<Arc<SurfTex>>,
    fixed: Arc<PlanFixed>,
    sh: Option<Arc<Shader>>,
    texs: Vec<TexRef>,
    uni: Vec<u32>,
}

fn f(v: u32) -> f32 {
    f32::from_bits(v)
}
/// Échantillon de la mémoire (plein, ou clairsemé pour la vérification d'une image à l'autre).
fn mem_hash(mem: &Mem, r: &[(u32, u32)], full: bool) -> u64 {
    let mut h = 0u64;
    for &(a, n) in r {
        let n = n.min(mem.room(a));
        let b = mem.bytes(a, n);
        h = h.rotate_left(7) ^ if full || b.len() < 4096 {
            crate::jit::hash_mem(b)
        } else {
            let mut x = 0u64;
            let step = (b.len() / 64) & !7;
            for k in 0..64 {
                x = (x ^ u64::from_le_bytes(b[k * step..k * step + 8].try_into().unwrap())).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
            }
            x
        };
    }
    h
}

impl Gpu {
    pub fn new(dir: Option<&Path>) -> Gpu {
        let threads = std::env::var("WIIU_THREADS_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).min(8));
        Gpu { regs: vec![0; 0xE000], contexts: HashMap::new(), context: 0, surfs: Vec::new(), textures: MixMap::default(), shaders: latte::Cache::new(dir), queue: Vec::new(), ctx: Ctx::new(), pool: raster::Pool::new(threads.saturating_sub(1)), frame: 0, version: 0, stats: Stats::default(), log: Vec::new(), index_type: 0, instances: 1, hw: None, plan: None, debug: std::env::var_os("WIIU_GPU_LOG").is_some(), why: "", layouts: MixMap::default(), state_gen: 0, surfs_gen: 0, last: None, seen: MixMap::default(), fetches: MixMap::default(), ranks: Vec::new(), mark: 0, scratch: Scratch::default() }
    }
    /// Dessin sur le processeur graphique (Err : aucun utilisable, le dessin logiciel reste).
    pub fn enable_hw(&mut self, dir: Option<&Path>, o: &gfx::Opts) -> Result<(), String> {
        let h = Hw::new(dir, o)?;
        gfx::log(&format!("[wiiu] dessin sur le processeur graphique : {}", h.name));
        self.hw = Some(h);
        self.last = None;
        Ok(())
    }
    /// Résolution interne : les surfaces reviennent chez l'hôte et repartent à la nouvelle taille.
    pub fn set_scale(&mut self, k: u32) {
        let Some(max) = self.hw.as_ref().map(|h| h.max_k) else { return };
        let k = k.clamp(1, max);
        if self.hw.as_ref().is_some_and(|h| h.k == k) {
            return;
        }
        self.flush();
        self.last = None;
        for i in 0..self.surfs.len() {
            self.host(i);
            self.surfs[i].loc = 0;
            self.surfs[i].g = None;
        }
        let h = self.hw.as_mut().unwrap();
        h.submit();
        h.k = k;
    }
    /// Copie de l'hôte mise à jour (relue du processeur graphique au besoin).
    pub fn host(&mut self, k: usize) {
        let s = &mut self.surfs[k];
        if s.loc == 1 {
            if let (Some(hw), Some(g)) = (self.hw.as_mut(), s.g.as_ref()) {
                hw.download(g, &s.t);
                if self.debug {
                    eprintln!("[gx2] surface {:08x} ({} × {}, format {}, rangement {}) relue : {}", s.base, s.t.w, s.t.h, s.t.format, s.l.mode, self.why);
                }
            }
            s.loc = 2;
        }
        self.why = "";
    }
    /// Texture de la surface, créée au besoin (contenu pas forcément à jour) ; None : format non rendu ici.
    fn gpu_tex(&mut self, k: usize) -> Option<Arc<SurfTex>> {
        let hw = self.hw.as_mut()?;
        let s = &mut self.surfs[k];
        if s.g.is_none() {
            s.g = Some(hw.surf(&s.t)?);
        }
        s.g.clone()
    }
    /// Texture de la surface, à jour.
    fn on_gpu(&mut self, k: usize) -> Option<Arc<SurfTex>> {
        let g = self.gpu_tex(k)?;
        let s = &mut self.surfs[k];
        if s.loc == 0 {
            self.hw.as_mut()?.upload(&g, &s.t);
            s.loc = 2;
        }
        Some(g)
    }
    #[inline]
    pub fn r(&self, a: u32) -> u32 {
        self.regs[((a - REGS) >> 2) as usize]
    }
    pub fn set(&mut self, a: u32, v: u32) {
        let i = (a.wrapping_sub(REGS) >> 2) as usize;
        if let Some(x) = self.regs.get_mut(i) {
            if *x != v {
                *x = v;
                // Registres de contexte, sauf ceux que `state` ne lit pas et qui changent souvent : constantes,
                // premier sommet, zone de vue, nuanceur de lecture.
                if (0x2_8000..0x2_9000).contains(&a) && !matches!(a, 0x2_8140..0x2_8200 | 0x2_8940..0x2_8A00 | 0x2_8408 | 0x2_843C..0x2_8454 | 0x2_8894..0x2_889C) {
                    self.state_gen += 1;
                }
            }
        }
    }
    fn note(&mut self, s: String) {
        if self.log.len() < 24 && !self.log.contains(&s) {
            self.log.push(s);
        }
    }
    /// Change d'état sauvegardé (GX2SetContextState).
    pub fn set_context(&mut self, a: u32, fresh: bool) {
        // Le même contexte : rangé puis repris, rien ne change.
        if a == 0 || a == self.context {
            return;
        }
        if self.context != 0 {
            match self.contexts.get_mut(&self.context) {
                Some(r) => r.copy_from_slice(&self.regs),
                None => {
                    self.contexts.insert(self.context, self.regs.clone());
                }
            }
        }
        if !fresh {
            if let Some(r) = self.contexts.get(&a) {
                self.regs.copy_from_slice(r);
                self.state_gen += 1;
            }
        }
        self.context = a;
    }

    // --- Paquets ---

    pub fn run(&mut self, mem: &Mem, w: &[u32]) {
        let mut i = 0;
        while i < w.len() {
            let h = w[i];
            match h >> 30 {
                3 => {
                    let n = (h >> 16 & 0x3FFF) as usize + 1;
                    let b = w.get(i + 1..(i + 1 + n).min(w.len())).unwrap_or(&[]);
                    self.packet(mem, h >> 8 & 0xFF, b);
                    i += 1 + n;
                }
                2 => i += 1,
                0 => {
                    let n = (h >> 16 & 0x3FFF) as usize + 1;
                    for k in 0..n {
                        if let Some(&v) = w.get(i + 1 + k) {
                            self.set(((h & 0xFFFF) + k as u32) * 4, v);
                        }
                    }
                    i += 1 + n;
                }
                _ => return,
            }
        }
    }
    fn packet(&mut self, mem: &Mem, op: u32, b: &[u32]) {
        let base = match op {
            0x68 => 0x8000,
            0x69 => 0x2_8000,
            0x6A => 0x3_0000,
            0x6B => 0x3_E380,
            0x6C => 0x3_E200,
            0x6D => 0x3_8000,
            0x6E => 0x3_C000,
            0x6F => 0x3_CFF0,
            _ => 0,
        };
        if base != 0 {
            if let Some((&o, v)) = b.split_first() {
                for (k, &v) in v.iter().enumerate() {
                    self.set(base + ((o & 0xFFFF) + k as u32) * 4, v);
                }
            }
            return;
        }
        match op {
            0x2A => self.index_type = b.first().copied().unwrap_or(0),
            0x2F => self.instances = b.first().copied().unwrap_or(1),
            // DRAW_INDEX_AUTO : nombre, initiateur.
            0x2D => self.draw(mem, None, b.first().copied().unwrap_or(0)),
            // DRAW_INDEX_2 : taille maximale, adresse, (haut), nombre, initiateur.
            0x27 if b.len() >= 4 => self.draw(mem, Some(b[1]), b[3]),
            0x32 if b.len() >= 3 => self.call_list(mem, b[0], b[2] * 4),
            // Propres à cette machine (NOP marqué).
            0x10 if b.first() == Some(&0x5249_4F4D) => self.custom(mem, &b[1..]),
            _ => {}
        }
    }
    pub fn call_list(&mut self, mem: &Mem, a: u32, n: u32) {
        let w: Vec<u32> = mem.bytes(a, n & !3).chunks_exact(4).map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]])).collect();
        self.run(mem, &w);
    }
    fn custom(&mut self, mem: &Mem, b: &[u32]) {
        match b {
            // Effacement de couleur : registres de la cible, couleur.
            [1, base, size, info, view, r, g, bl, a, ..] => {
                let c = [f(*r), f(*g), f(*bl), f(*a)];
                if let Some(k) = self.color_surf(mem, *base, *size, *info, *view) {
                    self.flush();
                    let (n, sw, fmt, num) = (tex::comps(self.surfs[k].t.format).0.len(), info >> 16 & 3, self.surfs[k].t.format, self.surfs[k].t.num);
                    let t = self.surfs[k].t.clone();
                    let mut e = [0u8; 16];
                    // Couleur donnée en flottants ; convertie pour les cibles entières.
                    let c = match num {
                        tex::UINT => c.map(|v| f32::from_bits(v as u32)),
                        tex::SINT => c.map(|v| f32::from_bits(v as i32 as u32)),
                        _ => c,
                    };
                    tex::pack(fmt, num, raster::swap_out(sw, n, c), &mut e[..t.bpp]);
                    if sw == 0 {
                        if let Some(g) = self.gpu_tex(k) {
                            self.hw.as_mut().unwrap().clear_color(&g, c, &e[..t.bpp]);
                            self.touch(k);
                            self.surfs[k].loc = 1;
                            return;
                        }
                    }
                    self.surfs[k].loc = 0;
                    if t.bpp == 4 {
                        let v = [e[0], e[1], e[2], e[3]];
                        // SAFETY : tableaux de quatre octets, sans contrainte d’alignement.
                        let (_, d, _) = unsafe { t.bytes().align_to_mut::<[u8; 4]>() };
                        d.fill(v);
                    } else {
                        for p in t.bytes().chunks_exact_mut(t.bpp) {
                            p.copy_from_slice(&e[..t.bpp]);
                        }
                    }
                    self.touch(k);
                }
            }
            // Effacement de profondeur et de gabarit.
            [2, base, size, info, view, z, s, flags, ..] => {
                if let Some(k) = self.depth_surf(mem, *base, *size, *info, *view) {
                    self.flush();
                    // Effacement partiel : l'autre moitié doit être à jour là où il se fait.
                    let g = if flags & 3 == 3 { self.gpu_tex(k) } else { self.on_gpu(k) };
                    if let Some(g) = g {
                        self.hw.as_mut().unwrap().clear_depth(&g, (flags & 1 != 0).then(|| f(*z)), (flags & 2 != 0).then_some(*s & 0xFF));
                        self.touch(k);
                        self.surfs[k].loc = 1;
                        return;
                    }
                    self.host(k);
                    self.surfs[k].loc = 0;
                    let t = self.surfs[k].t.clone();
                    let (zs, ss) = t.zs();
                    if flags & 1 != 0 {
                        zs.fill(raster::quant_z(t.format, f(*z)));
                    }
                    if flags & 2 != 0 {
                        ss.fill(*s as u8);
                    }
                    self.touch(k);
                }
            }
            _ => {}
        }
    }

    // --- Surfaces ---

    fn touch(&mut self, k: usize) {
        self.version += 1;
        self.surfs[k].dirty = true;
        self.surfs[k].version = self.version;
    }
    fn write_back(&mut self, mem: &Mem, k: usize) {
        if !self.surfs[k].dirty {
            return;
        }
        self.flush();
        if self.why.is_empty() {
            self.why = "rangement en mémoire";
        }
        self.host(k);
        let s = &mut self.surfs[k];
        s.dirty = false;
        if let Some(p) = mem.ptr(s.base, 1) {
            let room = mem.room(s.base);
            if s.t.depth {
                let mut d = s.t.pack_depth();
                tile::copy(p, room, &s.l, s.slice, s.t.w as u32, s.t.h as u32, &mut d, true);
            } else {
                tile::copy(p, room, &s.l, s.slice, s.t.w as u32, s.t.h as u32, s.t.bytes(), true);
            }
        }
        let (a, n) = (s.base, s.size);
        for e in self.textures.values_mut() {
            if e.range.iter().any(|&(b, m)| b < a.saturating_add(n) && a < b.saturating_add(m)) {
                e.stale = true;
            }
        }
    }
    /// Surfaces modifiées qui touchent une zone : rangées en mémoire.
    pub fn sync(&mut self, mem: &Mem, a: u32, n: u32) {
        for k in 0..self.surfs.len() {
            let s = &self.surfs[k];
            if s.dirty && s.base < a.saturating_add(n) && a < s.base.saturating_add(s.size) {
                self.write_back(mem, k);
            }
        }
    }
    /// La zone a été écrite : surfaces oubliées, textures à revoir.
    pub fn written(&mut self, a: u32, n: u32, drop_dirty: bool) {
        let hit = |b: u32, m: u32| b < a.saturating_add(n) && a < b.saturating_add(m);
        if self.surfs.iter().any(|s| hit(s.base, s.size) && (drop_dirty || !s.dirty)) {
            self.flush();
            let mut i = 0;
            while i < self.surfs.len() {
                let s = &self.surfs[i];
                if hit(s.base, s.size) && (drop_dirty || !s.dirty) {
                    self.surfs.remove(i);
                    self.surfs_gen += 1;
                    self.textures.retain(|_, e| e.from.is_none());
                } else {
                    i += 1;
                }
            }
        }
        for e in self.textures.values_mut() {
            if !e.stale && e.range.iter().any(|&(b, m)| hit(b, m)) {
                e.stale = true;
            }
        }
    }
    /// Surfaces linéaires : visibles du programme dès la fin du dessin.
    pub fn sync_linear(&mut self, mem: &Mem) {
        self.flush();
        for k in 0..self.surfs.len() {
            if self.surfs[k].dirty && matches!(self.surfs[k].l.mode, 0 | 1 | 16) {
                self.why = "surface linéaire à la fin du dessin";
                self.write_back(mem, k);
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn surf(&mut self, mem: &Mem, base: u32, mode: u32, pitch: u32, height: u32, slice: u32, format: u32, num: u32, depth: bool) -> Option<usize> {
        let bpp = tex::bpp(format).0;
        let (a, sw) = if tile::is_macro(mode) { (base & !0x700, base >> 8 & 7) } else { (base, 0) };
        let l = tile::Layout { mode, bpp, pitch, height, depth, swizzle: sw };
        if let Some(k) = self.surfs.iter().position(|s| s.base == a && s.l == l && s.slice == slice && s.t.format == format && s.t.num == num) {
            return Some(k);
        }
        let per = (pitch as u64 * height as u64 * bpp as u64 / 8) as u32;
        let t = tile::thickness(mode);
        let size = per * (slice / t * t + t);
        if a == 0 || pitch == 0 || height == 0 || pitch > 8192 || height > 8192 || mem.ptr(a, 1).is_none() {
            return None;
        }
        // Autre vue de la même mémoire : rangée, puis oubliée.
        let hit = |s: &Surf| {
            let (b, n) = (s.base + per.min(s.size) * 0, s.size);
            let first = a + per * (slice / t * t);
            let sfirst = b + (s.l.pitch * s.l.height * s.l.bpp / 8) * (s.slice / tile::thickness(s.l.mode) * tile::thickness(s.l.mode));
            sfirst < a + size && first < b + n
        };
        self.flush();
        let mut i = 0;
        while i < self.surfs.len() {
            if hit(&self.surfs[i]) {
                self.why = "autre vue de la même mémoire";
                self.write_back(mem, i);
                self.surfs.remove(i);
                self.surfs_gen += 1;
                self.textures.retain(|_, e| e.from.is_none());
            } else {
                i += 1;
            }
        }
        let tg = Target::new(pitch as usize, height as usize, format, num, depth);
        if let Some(p) = mem.ptr(a, 1) {
            let room = mem.room(a);
            if depth {
                let mut d = vec![0; (pitch * height * bpp / 8) as usize];
                tile::copy(p, room, &l, slice, pitch, height, &mut d, false);
                tg.unpack_depth(&d);
            } else {
                tile::copy(p, room, &l, slice, pitch, height, tg.bytes(), false);
            }
        }
        self.version += 1;
        self.surfs_gen += 1;
        self.surfs.push(Surf { base: a, l, slice, size, t: Arc::new(tg), dirty: false, version: self.version, g: None, loc: 0 });
        Some(self.surfs.len() - 1)
    }
    pub fn color_surf(&mut self, mem: &Mem, base: u32, size: u32, info: u32, view: u32) -> Option<usize> {
        let fmt = info >> 2 & 63;
        if fmt == 0 {
            return None;
        }
        let pitch = ((size & 0x3FF) + 1) * 8;
        let height = ((size >> 10 & 0xF_FFFF) + 1) * 64 / pitch;
        self.surf(mem, base << 8, info >> 8 & 15, pitch, height, view & 0x7FF, fmt, info >> 12 & 7, false)
    }
    pub fn depth_surf(&mut self, mem: &Mem, base: u32, size: u32, info: u32, view: u32) -> Option<usize> {
        let fmt = match info & 7 {
            1 => 5,
            2 | 3 => 17,
            4 | 5 => 18,
            6 => 14,
            7 => 28,
            _ => return None,
        };
        let pitch = ((size & 0x3FF) + 1) * 8;
        let height = ((size >> 10 & 0xF_FFFF) + 1) * 64 / pitch;
        self.surf(mem, base << 8, info >> 15 & 15, pitch, height, view & 0x7FF, fmt, 0, true)
    }

    /// Ménage, de temps en temps : textures et surfaces qui ne servent plus depuis longtemps.
    pub fn tidy(&mut self, mem: &Mem) {
        if self.frame % 120 != 0 {
            return;
        }
        let f = self.frame;
        self.last = None;
        if self.seen.len() > 1024 {
            self.seen.clear();
        }
        if self.fetches.len() > 1024 {
            self.fetches.clear();
        }
        self.textures.retain(|_, e| f - e.frame < 600 || e.from.is_some());
        while self.surfs.len() > 64 {
            let k = (0..self.surfs.len()).min_by_key(|&k| self.surfs[k].version).unwrap();
            self.flush();
            self.write_back(mem, k);
            self.surfs.remove(k);
            self.surfs_gen += 1;
            self.textures.retain(|_, e| e.from.is_none());
        }
        if let Some(h) = self.hw.as_mut() {
            h.tidy();
        }
    }

    // --- Textures ---

    fn texture(&mut self, mem: &Mem, d: Desc) -> Arc<Texture> {
        // Une surface dessinée, vue telle quelle.
        let a = if tile::is_macro(d.mode) { d.base & !0x700 } else { d.base };
        let (bits, block) = tex::bpp(d.format);
        let single = d.level.1 == 0 && matches!(d.dim, 1 | 5 | 0);
        let found = self.surfs.iter().position(|s| s.base == a && s.l.mode == d.mode && s.l.bpp == bits && block == 1 && s.l.pitch == d.pitch && d.h as usize <= s.t.h && s.slice == d.slice.0 && d.slice.0 == d.slice.1);
        if let (Some(k), true) = (found, single) {
            let v = self.surfs[k].version;
            if let Some(e) = self.textures.get(&d) {
                if e.from == Some((self.surfs[k].base as usize, v)) {
                    return e.tex.clone();
                }
            }
            self.flush();
            self.why = "texture décodée";
            self.host(k);
            let t0 = std::time::Instant::now();
            let s = &self.surfs[k];
            let n = (bits / 8) as usize;
            let packed;
            let src: &[u8] = if s.t.depth {
                packed = s.t.pack_depth();
                &packed
            } else {
                s.t.bytes()
            };
            let mut lin = Vec::with_capacity((d.w * d.h) as usize * n);
            for y in 0..d.h as usize {
                lin.extend_from_slice(&src[y * s.t.w * n..][..(d.w as usize).min(s.t.w) * n]);
            }
            let rgba = tex::fits_rgba(d.format, d.num);
            let px = (d.w * d.h) as usize;
            let mut o = if rgba { tex::Texels::Rgba(vec![0; px]) } else { tex::Texels::Float(vec![[0.0; 4]; px]) };
            tex::decode(d.format, d.num, d.w, d.h, &lin, &mut o);
            // La tranche voulue est la seule chargée : vue comme une image simple.
            let dim = if d.dim == 5 { 1 } else { d.dim };
            let t = Arc::new(Texture { dim, levels: vec![tex::Level { w: d.w, h: d.h, d: 1, px: o }], srgb: rgba && d.num == tex::SRGB, int: matches!(d.num, tex::UINT | tex::SINT) && !tex::comps(d.format).1 });
            self.stats.decoded += 1;
            self.stats.t_tex += t0.elapsed().as_secs_f64();
            self.textures.insert(d, TexEntry { tex: t.clone(), range: d.range().into(), hash: 0, stale: false, frame: self.frame, from: Some((s.base as usize, v)) });
            return t;
        }
        let range: Arc<[(u32, u32)]> = self.textures.get(&d).map_or_else(|| d.range().into(), |e| e.range.clone());
        for &(a, n) in range.iter() {
            self.sync(mem, a, n);
        }
        if let Some(e) = self.textures.get_mut(&d) {
            if e.from.is_none() {
                if !e.stale && e.frame == self.frame {
                    return e.tex.clone();
                }
                e.frame = self.frame;
                let h = mem_hash(mem, &range, true);
                e.stale = false;
                if h == e.hash {
                    return e.tex.clone();
                }
            }
        }
        let t0 = std::time::Instant::now();
        let t = Arc::new(d.load(mem));
        self.stats.decoded += 1;
        self.stats.t_tex += t0.elapsed().as_secs_f64();
        let hash = mem_hash(mem, &range, true);
        self.textures.insert(d, TexEntry { tex: t.clone(), range, hash, stale: false, frame: self.frame, from: None });
        t
    }

    /// Ressources d'une étape (0 pixel, 1 sommet, 2 géométrie).
    fn binds(&mut self, mem: &Mem, stage: usize, p: &isa::Program, with_tex: bool) -> Binds {
        // Ressources d'un dessin passé, reprises (leurs listes sont déjà allouées).
        let mut b = self.scratch.binds.pop().unwrap_or_default();
        b.clear();
        b.blocks.resize(16, Vec::new());
        if p.cfile {
            let base = if stage == 0 { 0x3_0000 } else { 0x3_1000 };
            let i = ((base - REGS) >> 2) as usize;
            b.cfile.extend_from_slice(&self.regs[i..i + 1024]);
        }
        let (cache, sizes) = [(0x2_8940, 0x2_8140), (0x2_8980, 0x2_8180), (0x2_89C0, 0x2_81C0)][stage];
        for k in 0..16 {
            let n = p.blocks[k];
            if n == 0 {
                continue;
            }
            let rel = p.rel_blocks >> k & 1 != 0;
            let n = if rel { 4096 } else { n };
            let a = self.r(cache + 4 * k as u32) << 8;
            let have = (self.r(sizes + 4 * k as u32) * 64).min(n * 4).min(mem.room(a) / 4);
            let v = &mut b.blocks[k];
            if a != 0 {
                v.extend(mem.bytes(a, have * 4).chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            }
            v.resize(n as usize * 4, 0);
        }
        let i = ((0x3_E200 + [0, 32, 64][stage] * 4 - REGS) >> 2) as usize;
        b.loops.extend_from_slice(&self.regs[i..i + 32]);
        let (res, smp, border) = [(0, 0, 0xA400), (0xA0, 18, 0xA600), (0x150, 36, 0xA800)][stage];
        for t in &p.texs {
            if matches!(t.op, 7 | 8 | 0x0B | 0x0C) {
                continue;
            }
            let k = t.resource as usize;
            if b.tex.len() <= k {
                b.tex.resize(k + 1, None);
            }
            if b.tex[k].is_none() && with_tex {
                let i = ((0x3_8000 + (res + t.resource) * 28 - REGS) >> 2) as usize;
                let r: [u32; 7] = self.regs[i..i + 7].try_into().unwrap();
                if r[6] >> 30 == 2 && r[2] != 0 {
                    let d = Desc::from_regs(&r);
                    let tx = self.texture(mem, d);
                    let sel = [16, 19, 22, 25].map(|s| (r[4] >> s & 7) as u8);
                    b.tex[k] = Some(Bound { tex: tx, sel, first_level: d.level.0, last_level: d.level.1, slice: d.slice });
                }
            }
            let k = t.sampler as usize;
            if b.samplers.len() <= k {
                b.samplers.resize(k + 1, Sampler::default());
            }
            let i = ((0x3_C000 + (smp + t.sampler) * 12 - REGS) >> 2) as usize;
            let bc = std::array::from_fn(|j| f(self.r(border + t.sampler * 16 + 4 * j as u32)));
            b.samplers[k] = Sampler::from_regs(&self.regs[i..i + 3], bc);
        }
        // Tampons lus par VFETCH : ressources de l'étape.
        if p.cf.iter().any(|c| matches!(c, isa::Cf::Fetch(v) if v.iter().any(|x| matches!(x, isa::Fetch::Vtx(_))))) {
            for k in 0..176 {
                let i = ((0x3_8000 + (res + k) * 28 - REGS) >> 2) as usize;
                let r = &self.regs[i..i + 7];
                let ok = r[6] >> 30 == 3 && r[0] != 0;
                b.buffers.push(if ok { (mem.ptr(r[0], 1).map_or(0, |p| p as usize), (r[1].wrapping_add(1)).min(mem.room(r[0])), r[2] >> 8 & 0x7FF, [r[2] >> 20 & 0x1FF, r[2] >> 30]) } else { (0, 0, 0, [0; 2]) });
            }
        }
        b
    }
    fn shader(&mut self, mem: &Mem, start: u32, size: u32) -> Option<Arc<Shader>> {
        let a = self.r(start) << 8;
        let n = (self.r(size) << 3).min(mem.room(a)).min(1 << 20);
        if a == 0 || n == 0 {
            return None;
        }
        let code = mem.bytes(a, n);
        if let Some((c, s)) = self.seen.get(&(a, n)) {
            if c == code {
                return Some(s.clone());
            }
        }
        let r = self.shaders.lock().unwrap().get(code);
        match r {
            Ok(s) => {
                self.seen.insert((a, n), (code.to_vec(), s.clone()));
                Some(s)
            }
            Err(e) => {
                self.note(format!("nuanceur refusé : {e}"));
                None
            }
        }
    }

    // --- Dessin ---

    pub fn flush(&mut self) {
        if self.queue.is_empty() {
            return;
        }
        let t0 = std::time::Instant::now();
        self.stats.flushes += 1;
        self.stats.pixels += raster::run(&self.queue, &self.pool);
        self.queue.clear();
        self.stats.t_raster += t0.elapsed().as_secs_f64();
    }

    /// État de dessin d'après les registres.
    /// Rend aussi les surfaces de couleur et de profondeur, et dit si la profondeur sera écrite. Les ressources du
    /// nuanceur de pixels et les marques des surfaces sont posées ensuite, selon qui dessine.
    #[allow(clippy::type_complexity)]
    fn state(&mut self, mem: &Mem) -> Option<(State, Vec<usize>, Option<usize>, bool)> {
        let ps = self.shader(mem, 0x2_8840, 0x2_8844);
        let cc = self.r(0x2_8808);
        let target = if cc >> 4 & 7 != 0 { 0 } else { self.r(0x2_8238) & self.r(0x2_823C) };
        let mut colors = Vec::new();
        let mut ci = Vec::new();
        let (mut out, mut masks, mut blends, mut swaps) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let exports = (self.r(0x2_8854) >> 1 & 15).max(1);
        let mut used = Vec::new();
        for k in 0..8u32 {
            let m = target >> (4 * k) & 15;
            if m == 0 {
                continue;
            }
            let (base, size, info, view) = (self.r(0x2_8040 + 4 * k), self.r(0x2_8060 + 4 * k), self.r(0x2_80A0 + 4 * k), self.r(0x2_8080 + 4 * k));
            if base == 0 {
                continue;
            }
            let Some(s) = self.color_surf(mem, base, size, info, view) else { continue };
            colors.push(Some(self.surfs[s].t.clone()));
            used.push(self.surfs[s].base);
            ci.push(s);
            out.push(if cc >> 1 & 1 != 0 { 0 } else { k.min(exports - 1).min(7) as usize });
            masks.push(m);
            let bl = self.r(if cc >> 7 & 1 != 0 { 0x2_8780 + 4 * k } else { 0x2_8804 });
            let on = cc >> (8 + k) & 1 != 0;
            let (src, op, dst) = (bl & 31, bl >> 5 & 7, bl >> 8 & 31);
            let sep = bl >> 29 & 1 != 0;
            blends.push(Blend { on, src, dst, op, asrc: if sep { bl >> 16 & 31 } else { src }, adst: if sep { bl >> 24 & 31 } else { dst }, aop: if sep { bl >> 21 & 7 } else { op } });
            swaps.push(info >> 16 & 3);
        }
        let dc = self.r(0x2_8800);
        let (z_test, stencil) = (dc >> 1 & 1 != 0, dc & 1 != 0);
        let mut depth = None;
        if z_test || stencil {
            let (base, size, info, view) = (self.r(0x2_800C), self.r(0x2_8000), self.r(0x2_8010), self.r(0x2_8004));
            if base != 0 {
                depth = self.depth_surf(mem, base, size, info, view);
            }
        }
        if colors.is_empty() && depth.is_none() {
            return None;
        }
        let side = |b: u32, s: u32| StencilSide { func: dc >> b & 7, fail: dc >> (b + 3) & 7, zpass: dc >> (b + 6) & 7, zfail: dc >> (b + 9) & 7, refv: s as u8, mask: (s >> 8) as u8, write: (s >> 16) as u8 };
        let front = side(8, self.r(0x2_8430));
        let back = if dc >> 7 & 1 != 0 { side(20, self.r(0x2_8434)) } else { front };
        let (ic0, ic1) = (self.r(0x2_86CC), self.r(0x2_86D0));
        let vs_out: Vec<u32> = (0..10).flat_map(|i| (0..4).map(move |j| (i, j))).map(|(i, j)| self.r(0x2_8614 + 4 * i) >> (8 * j) & 0xFF).collect();
        let exported = (self.r(0x2_86C4) >> 1 & 31) as usize + 1;
        let inputs = (0..ic0 & 63)
            .map(|i| {
                let c = self.r(0x2_8644 + 4 * i);
                let sem = c & 0xFF;
                let param = vs_out.iter().take(exported).position(|&s| s == sem && s != 0xFF).map(|p| p as u8);
                Input { param, default: [[0.0; 4], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0; 4]][(c >> 8 & 3) as usize], flat: c >> 10 & 1 != 0, linear: c >> 12 & 1 != 0, sprite: c >> 17 & 1 != 0 }
            })
            .collect();
        let rect = |t: u32, b: u32| [(t & 0x3FFF) as i32, (t >> 16 & 0x3FFF) as i32, (b & 0x3FFF) as i32, (b >> 16 & 0x3FFF) as i32];
        let mut sc = rect(self.r(0x2_8240), self.r(0x2_8244));
        let mut dim = (8192, 8192);
        for t in colors.iter().flatten() {
            dim = (dim.0.min(t.w as i32), dim.1.min(t.h as i32));
        }
        if let Some(k) = depth {
            dim = (dim.0.min(self.surfs[k].t.w as i32), dim.1.min(self.surfs[k].t.h as i32));
        }
        sc = [sc[0].max(0), sc[1].max(0), sc[2].min(dim.0), sc[3].min(dim.1)];
        let at = self.r(0x2_8410);
        let sh = self.r(0x2_880C);
        let alpha = (at >> 3 & 1 != 0 && at & 7 != 7).then(|| (at & 7, f(self.r(0x2_8438))));
        // Une surface créée après une autre a pu la faire oublier : indices revus.
        for (k, b) in used.iter().enumerate() {
            let tg = colors[k].clone();
            match self.surfs.iter().position(|s| s.base == *b && tg.as_ref().is_some_and(|t| Arc::ptr_eq(t, &s.t))) {
                Some(i) => ci[k] = i,
                None => return None,
            }
        }
        if let Some(k) = depth {
            if k >= self.surfs.len() || !self.surfs[k].t.depth {
                return None;
            }
        }
        let dt = depth.map(|k| self.surfs[k].t.clone());
        let zdirty = dc >> 2 & 1 != 0 || stencil;
        let binds = Binds::default();
        let kills = ps.as_ref().is_some_and(|s| s.program.kill);
        Some((State {
            ps,
            binds,
            inputs,
            pos_gpr: (ic0 >> 8 & 1 != 0).then_some(ic0 >> 10 & 31),
            face: (ic1 >> 8 & 1 != 0).then_some((ic1 >> 12 & 31, ic1 >> 9 & 3)),
            colors,
            out,
            masks,
            blends,
            swaps,
            blend_const: [0x2_8414, 0x2_8418, 0x2_841C, 0x2_8420].map(|a| f(self.r(a))),
            rop: cc >> 16 & 0xFF,
            alpha,
            depth: dt,
            z_test,
            z_write: dc >> 2 & 1 != 0,
            z_func: dc >> 4 & 7,
            z_export: sh & 1 != 0,
            stencil: stencil.then_some([front, back]),
            scissor: sc,
            z_range: (f(self.r(0x2_82D0)), f(self.r(0x2_82D4))),
            kills,
            sample_mask: false,
        }, ci, depth, zdirty))
    }

    fn draw(&mut self, mem: &Mem, index: Option<u32>, count: u32) {
        if count == 0 || count > 1 << 22 || self.r(0x2_8810) >> 22 & 1 != 0 {
            return;
        }
        let gs = self.r(0x2_8A40) & 3 != 0;
        let vs = if gs { self.shader(mem, 0x2_8880, 0x2_8884) } else { self.shader(mem, 0x2_8858, 0x2_885C) };
        let Some(vs) = vs else {
            self.note("dessin sans nuanceur de sommets".into());
            return;
        };
        let t0 = std::time::Instant::now();
        // Indices.
        let base = self.r(0x2_8408);
        let mut idx = reuse(&mut self.scratch.idx);
        match index {
            None => idx.extend(0..count),
            Some(a) => {
                let (n, big) = match self.index_type & 15 {
                    0 | 4 => (2, self.index_type & 4 != 0),
                    _ => (4, self.index_type & 8 != 0),
                };
                let b = mem.bytes(a, (count * n).min(mem.room(a)));
                if n == 2 {
                    idx.extend(b.chunks_exact(2).map(|c| if big { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) } as u32))
                } else {
                    idx.extend(b.chunks_exact(4).map(|c| if big { u32::from_be_bytes([c[0], c[1], c[2], c[3]]) } else { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) }))
                }
            }
        }
        let restart = (index.is_some() && self.r(0x2_8A94) & 1 != 0).then(|| self.r(0x2_840C));
        // Les textures des sommets d'abord, puis l'état (qui prend les surfaces).
        let vb = self.binds(mem, 1, &vs.program, true);
        let fetch = self.fetch_ops(mem);
        let gens = (self.state_gen, self.surfs_gen);
        let again = match self.last.take().filter(|l| l.gens == gens) {
            // Mêmes réglages que le dessin d'avant : reste à voir que le microcode est bien le même.
            Some(l) => match (self.shader(mem, 0x2_8840, 0x2_8844), &l.st.ps) {
                (Some(a), Some(b)) if Arc::ptr_eq(&a, b) => Some(l),
                (None, None) => Some(l),
                _ => None,
            },
            None => None,
        };
        let (mut st, ci, di, zdirty, fixed) = match again {
            Some(l) => (l.st, l.ci, l.di, l.zdirty, Some(l.fixed)),
            None => {
                let Some((s, ci, di, z)) = self.state(mem) else { return };
                (Arc::new(s), ci, di, z, None)
            }
        };
        self.plan = None;
        if self.hw.is_some() {
            match self.hw_plan(mem, &st, &ci, di, fixed) {
                Ok(p) => {
                    self.last = Some(Last { gens: (self.state_gen, self.surfs_gen), st: st.clone(), ci: ci.clone(), di, zdirty, fixed: p.fixed.clone() });
                    self.plan = Some(p);
                }
                Err(e) => {
                    self.stats.fallbacks += 1;
                    self.note(format!("dessin logiciel : {e}"));
                }
            }
        }
        let loc = if self.plan.is_some() {
            self.stats.hw_draws += 1;
            1
        } else {
            // Dessin logiciel : surfaces chez l'hôte, puis ressources du nuanceur (textures décodées).
            for &k in ci.iter().chain(&di) {
                self.why = "dessin logiciel";
                self.host(k);
            }
            if let Some(s) = st.ps.clone() {
                let b = self.binds(mem, 0, &s.program, true);
                Arc::get_mut(&mut st).expect("état propre à ce dessin").binds = b;
            }
            0
        };
        for &k in &ci {
            self.touch(k);
            self.surfs[k].loc = loc;
        }
        if let (Some(k), true) = (di, zdirty) {
            self.touch(k);
            self.surfs[k].loc = loc;
        }
        self.stats.draws += 1;
        let prim = self.r(0x8958) & 63;
        let instances = self.instances.clamp(1, 1 << 16);
        for inst in 0..instances {
            // Sommets distincts, dans l'ordre d'apparition.
            let mut order = reuse(&mut self.scratch.order);
            let mut map: HashMap<u32, u32> = HashMap::new();
            self.mark = self.mark.wrapping_add(1);
            if self.mark == 0 {
                self.ranks.clear();
                self.mark = 1;
            }
            let (ranks, mark) = (&mut self.ranks, self.mark);
            let mut ind = reuse(&mut self.scratch.ind);
            for &i in &idx {
                if restart == Some(i) {
                    ind.push(u32::MAX);
                } else if index.is_none() {
                    order.push(i);
                    ind.push(i);
                } else if i < 1 << 20 {
                    let k = i as usize;
                    if k >= ranks.len() {
                        ranks.resize((k + 1).next_power_of_two(), (0, 0));
                    }
                    if ranks[k].0 != mark {
                        ranks[k] = (mark, order.len() as u32);
                        order.push(i);
                    }
                    ind.push(ranks[k].1);
                } else {
                    ind.push(*map.entry(i).or_insert_with(|| {
                        order.push(i);
                        order.len() as u32 - 1
                    }));
                }
            }
            let n = self.params_needed(&st);
            let mut o = self.vertices(mem, &vs, &vb, &fetch, &order, base, inst, n, gs);
            self.stats.verts += order.len() as u64;
            let prim = if gs {
                let Some((v, p, i)) = self.geometry(mem, &o, &ind, prim, n) else {
                    self.plan = None;
                    return;
                };
                o = Out { pos: v, params: p, ring: Vec::new(), size: Vec::new() };
                ind = i;
                4
            } else {
                prim
            };
            self.assemble(&st, o, &ind, prim, n);
            self.scratch.order = order;
            self.scratch.ind = ind;
        }
        self.scratch.idx = idx;
        self.scratch.binds.push(vb);
        if let Some(p) = self.plan.take() {
            self.scratch.uni = p.uni;
        }
        self.stats.t_vertex += t0.elapsed().as_secs_f64();
        if self.queue.len() >= 2000 {
            self.flush();
        }
    }
    fn params_needed(&self, st: &State) -> usize {
        st.inputs.iter().filter_map(|i| i.param).map(|p| p as usize + 1).max().unwrap_or(0)
    }

    /// Lectures d'attributs du nuanceur de lecture : (lecture, registre de destination).
    fn fetch_ops(&mut self, mem: &Mem) -> FetchOps {
        let a = self.r(0x2_8894) << 8;
        let n = (self.r(0x2_8898) << 3).min(mem.room(a)).min(0x2000);
        if a == 0 || n == 0 {
            return FetchOps::default();
        }
        let code = mem.bytes(a, n);
        let i = ((0x2_8380 - REGS) >> 2) as usize;
        let sem: [u32; 32] = self.regs[i..i + 32].try_into().unwrap();
        if let Some(e) = self.fetches.get(&(a, n)) {
            if e.code == code && e.sem == sem {
                return e.ops.clone();
            }
        }
        let w: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let p = isa::decode(&w, false);
        let mut v = Vec::new();
        for c in &p.cf {
            let isa::Cf::Fetch(l) = c else { continue };
            for x in l {
                let isa::Fetch::Vtx(x) = x else { continue };
                let dst = if x.op == 1 {
                    match (0..32).find(|i| self.r(0x2_8380 + 4 * i) & 0xFF == x.dst) {
                        Some(i) => i + 1,
                        None => continue,
                    }
                } else {
                    x.dst
                };
                // Pas de répétition par instance : rangé dans le mot 3 (voir GX2InitFetchShaderEx).
                v.push((*x, dst, 0));
            }
        }
        let ops = Arc::new(v);
        self.fetches.insert((a, n), FetchEntry { code: code.to_vec(), sem, ops: ops.clone() });
        ops
    }

    #[allow(clippy::too_many_arguments)]
    fn vertices(&mut self, mem: &Mem, vs: &Shader, vb: &Binds, fetch: &[(isa::Vtx, u32, u32)], order: &[u32], base: u32, inst: u32, n: usize, gs: bool) -> Out {
        let count = order.len();
        let mut o = Out { pos: reuse(&mut self.scratch.pos), params: reuse(&mut self.scratch.params), ring: Vec::new(), size: Vec::new() };
        o.pos.reserve(count);
        o.params.reserve(count * n);
        struct Attr {
            p: *const u8,
            len: u32,
            stride: u32,
            bytes: u32,
            x: isa::Vtx,
            dst: usize,
            /// Flottants de 32 bits en gros-boutiste : leur nombre (0 : autre format).
            floats: usize,
        }
        let attrs: Vec<Attr> = fetch
            .iter()
            .map(|(x, dst, _)| {
                let k = 0xA0 + x.buffer;
                let i = ((0x3_8000 + k * 28 - REGS) >> 2) as usize;
                let r = &self.regs[i..i + 7];
                let len = r[1].wrapping_add(1).min(mem.room(r[0]));
                Attr { p: mem.ptr(r[0], 1).map_or(std::ptr::null(), |p| p as *const u8), len: if r[6] >> 30 == 3 { len } else { 0 }, stride: r[2] >> 8 & 0x7FF, bytes: tex::bpp(x.format).0 / 8, x: *x, dst: *dst as usize & 127, floats: if x.endian == 2 { match x.format { 30 => 2, 48 => 3, 35 => 4, _ => 0 } } else { 0 } }
            })
            .collect();
        let size = self.r(0x2_881C) >> 16 & 1 != 0;
        let c = &mut *self.ctx;
        c.bind(vb, &vs.program);
        c.mask = ONES;
        for quad in order.chunks(4) {
            for g in &mut c.gpr[..vs.program.gprs as usize] {
                *g = [[0; 4]; 4];
            }
            let mut id = [0u32; 4];
            for l in 0..4 {
                id[l] = quad.get(l).copied().unwrap_or(quad[0]).wrapping_add(base);
                c.gpr[0][0][l] = id[l];
                c.gpr[0][3][l] = inst;
            }
            for a in &attrs {
                // Valeurs lues [composante][sommet].
                let mut v = [[0u32; 4]; 4];
                for l in 0..4 {
                    let i = if a.x.kind == 1 { inst } else { id[l] };
                    let at = i as u64 * a.stride as u64 + a.x.offset as u64;
                    if at + a.bytes as u64 > a.len as u64 || a.p.is_null() {
                        continue;
                    }
                    // SAFETY : borné par la taille du tampon et de la zone.
                    let s = unsafe { std::slice::from_raw_parts(a.p.add(at as usize), a.bytes as usize) };
                    if a.floats != 0 {
                        v[3][l] = 1f32.to_bits();
                        for (v, b) in v[..a.floats].iter_mut().zip(s.chunks_exact(4)) {
                            v[l] = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
                        }
                    } else {
                        let e = latte::vertex_element(s, a.x.format, a.x.num, a.x.signed, a.x.endian);
                        (0..4).for_each(|k| v[k][l] = e[k].to_bits());
                    }
                }
                let one = if a.x.num == 1 { 1 } else { 1f32.to_bits() };
                for (g, s) in c.gpr[a.dst].iter_mut().zip(a.x.dst_sel) {
                    *g = match s {
                        0..=3 => v[s as usize],
                        5 => [one; 4],
                        7 => continue,
                        _ => [0; 4],
                    };
                }
            }
            c.ring.clear();
            vs.run(c);
            for l in 0..quad.len() {
                let g = |v: &[latte::V; 4]| [f(v[0][l]), f(v[1][l]), f(v[2][l]), f(v[3][l])];
                if gs {
                    o.ring.push(c.ring.iter().map(|r| [r[0][l], r[1][l], r[2][l], r[3][l]]).collect());
                    o.pos.push([0.0; 4]);
                    continue;
                }
                o.pos.push(g(&c.pos[0]));
                if size {
                    o.size.push(f(c.pos[1][0][l]));
                }
                for k in 0..n {
                    o.params.push(g(&c.param[k]));
                }
            }
        }
        o
    }

    /// Nuanceur de géométrie : primitives d'entrée → triangles (sommets, paramètres, indices).
    #[allow(clippy::type_complexity)]
    fn geometry(&mut self, mem: &Mem, o: &Out, ind: &[u32], prim: u32, n: usize) -> Option<(Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<u32>)> {
        let gs = self.shader(mem, 0x2_886C, 0x2_8870)?;
        let copy = self.shader(mem, 0x2_8858, 0x2_885C)?;
        let gb = self.binds(mem, 2, &gs.program, true);
        let cb = self.binds(mem, 1, &copy.program, true);
        let per = match prim {
            1 => 1,
            2 => 2,
            10 => 4,
            12 => 6,
            _ => 3,
        };
        let mut list = Vec::new();
        match prim {
            6 => {
                for k in 0..ind.len().saturating_sub(2) {
                    list.push(if k & 1 == 0 { vec![ind[k], ind[k + 1], ind[k + 2]] } else { vec![ind[k + 1], ind[k], ind[k + 2]] });
                }
            }
            3 => list.extend(ind.windows(2).map(|w| w.to_vec())),
            _ => list.extend(ind.chunks_exact(per).map(|w| w.to_vec())),
        }
        let strip = self.r(0x2_8A6C) & 3;
        let (mut v, mut p, mut out) = (Vec::new(), Vec::new(), Vec::new());
        let item = o.ring.iter().map(|r| r.len()).max().unwrap_or(0);
        for (pid, verts) in list.iter().enumerate() {
            let c = &mut *self.ctx;
            c.bind(&gb, &gs.program);
            c.mask = [u32::MAX, 0, 0, 0];
            c.gpr.iter_mut().for_each(|g| *g = [[0; 4]; 4]);
            let mut ring = vec![[[0u32; 4]; 4]; item * verts.len()];
            for (j, &i) in verts.iter().enumerate() {
                for (k, r) in o.ring.get(i as usize).into_iter().flatten().enumerate() {
                    for x in 0..4 {
                        ring[j * item + k][x] = [r[x]; 4];
                    }
                }
            }
            for (j, ch) in [(0usize, 0usize), (1, 1), (2, 3)] {
                c.gpr[0][ch] = [(j * item * 16) as u32; 4];
            }
            c.gpr[0][2] = [pid as u32; 4];
            c.ring = ring;
            c.ring_in = true;
            c.emitted.clear();
            gs.run(c);
            let em = std::mem::take(&mut c.emitted);
            let mut run: Vec<u32> = Vec::new();
            for e in em {
                if e.mask[0] == 0 {
                    continue;
                }
                if !e.ring.is_empty() {
                    c.bind(&cb, &copy.program);
                    c.mask = ONES;
                    c.gpr.iter_mut().for_each(|g| *g = [[0; 4]; 4]);
                    c.ring = e.ring;
                    copy.run(c);
                    let g = |v: &[latte::V; 4]| [f(v[0][0]), f(v[1][0]), f(v[2][0]), f(v[3][0])];
                    run.push(v.len() as u32);
                    v.push(g(&c.pos[0]));
                    for k in 0..n {
                        p.push(g(&c.param[k]));
                    }
                    if strip == 2 && run.len() >= 3 {
                        let k = run.len();
                        out.extend(if k & 1 == 1 { [run[k - 3], run[k - 2], run[k - 1]] } else { [run[k - 2], run[k - 3], run[k - 1]] });
                    }
                }
                if e.cut {
                    run.clear();
                }
            }
            c.ring_in = false;
        }
        Some((v, p, out))
    }

    /// Primitives → triangles découpés, projetés et mis en file.
    fn assemble(&mut self, st: &Arc<State>, o: Out, ind: &[u32], prim: u32, n: usize) {
        let su = self.r(0x2_8814);
        let cull = (su & 1 != 0, su & 2 != 0, su & 4 != 0);
        let clip = self.r(0x2_8810);
        let vp: [f32; 6] = std::array::from_fn(|i| f(self.r(0x2_843C + 4 * i as u32)));
        let units = [f(self.r(0x2_8E00)) / 16.0, f(self.r(0x2_8E04)), f(self.r(0x2_8E08)) / 16.0, f(self.r(0x2_8E0C)), f(self.r(0x2_8DFC))];
        let offs = [if su >> 11 & 1 != 0 { (units[0], units[1], units[4]) } else { (0.0, 0.0, 0.0) }, if su >> 12 & 1 != 0 { (units[2], units[3], units[4]) } else { (0.0, 0.0, 0.0) }];
        let mut d = Draw { st: st.clone(), verts: reuse(&mut self.scratch.verts), params: Vec::new(), n, tris: Vec::new(), flat: self.plan.is_some().then(|| reuse(&mut self.scratch.tris)) };
        let project = |p: [f32; 4]| {
            let iw = 1.0 / p[3];
            Vertex::new([p[0] * iw * vp[0] + vp[1], p[1] * iw * vp[2] + vp[3], p[2] * iw * vp[4] + vp[5], iw])
        };
        // Sommets entiers projetés d'avance ; ceux des triangles découpés s'ajoutent à la suite.
        let outcode = |p: &[f32; 4]| -> u32 {
            let w = p[3];
            let mut c = 0;
            for (i, v) in clip_planes(p, clip).into_iter().enumerate() {
                if v.is_nan() || v < 0.0 {
                    c |= 1 << i;
                }
            }
            if w.is_nan() {
                c |= 1 << 31;
            }
            c
        };
        let mut codes = reuse(&mut self.scratch.codes);
        codes.extend(o.pos.iter().map(outcode));
        d.verts.extend(o.pos.iter().map(|p| project(*p)));
        d.params = o.params;
        let tri = |d: &mut Draw, a: u32, b: u32, c: u32, cull: (bool, bool, bool)| {
            let i = [a, b, c].map(|x| x as usize);
            if i.iter().any(|&x| x >= codes.len()) {
                return;
            }
            let k = i.map(|x| codes[x]);
            if k[0] & k[1] & k[2] != 0 || (k[0] | k[1] | k[2]) >> 31 != 0 {
                return;
            }
            if k[0] | k[1] | k[2] == 0 {
                push_tri(d, [a, b, c], cull, offs);
                return;
            }
            // Découpe (Sutherland-Hodgman) contre chaque plan franchi.
            let mut poly: Vec<([f32; 4], Vec<[f32; 4]>)> = i.iter().map(|&x| (o.pos[x], d.params[x * n..x * n + n].to_vec())).collect();
            for pl in 0..8 {
                if (k[0] | k[1] | k[2]) >> pl & 1 == 0 {
                    continue;
                }
                let mut out: Vec<([f32; 4], Vec<[f32; 4]>)> = Vec::new();
                for j in 0..poly.len() {
                    let (p, q) = (&poly[j], &poly[(j + 1) % poly.len()]);
                    let (dp, dq) = (clip_planes(&p.0, clip)[pl], clip_planes(&q.0, clip)[pl]);
                    if dp >= 0.0 {
                        out.push(p.clone());
                    }
                    if (dp >= 0.0) != (dq >= 0.0) {
                        let t = dp / (dp - dq);
                        let mix = |x: [f32; 4], y: [f32; 4]| std::array::from_fn(|c| x[c] + (y[c] - x[c]) * t);
                        out.push((mix(p.0, q.0), p.1.iter().zip(&q.1).map(|(x, y)| mix(*x, *y)).collect()));
                    }
                }
                poly = out;
                if poly.len() < 3 {
                    return;
                }
            }
            let first = d.verts.len() as u32;
            // Plat : la valeur du premier sommet vaut pour tout le polygone.
            let flat: Vec<usize> = st.inputs.iter().filter(|x| x.flat).filter_map(|x| x.param).map(|p| p as usize).collect();
            let keep: Vec<[f32; 4]> = flat.iter().map(|&p| d.params[i[0] * n + p]).collect();
            for (p, mut a) in poly.iter().map(|x| (x.0, x.1.clone())) {
                for (x, v) in flat.iter().zip(&keep) {
                    a[*x] = *v;
                }
                d.verts.push(project(p));
                d.params.extend(a);
            }
            for j in 1..poly.len() as u32 - 1 {
                push_tri(d, [first, first + j, first + j + 1], cull, offs);
            }
        };
        let no_cull = (false, false, cull.2);
        for r in ind.split(|&i| i == u32::MAX) {
            match prim {
                4 => r.chunks_exact(3).for_each(|t| tri(&mut d, t[0], t[1], t[2], cull)),
                6 => (0..r.len().saturating_sub(2)).for_each(|k| if k & 1 == 0 { tri(&mut d, r[k], r[k + 1], r[k + 2], cull) } else { tri(&mut d, r[k], r[k + 2], r[k + 1], cull) }),
                5 => (1..r.len().saturating_sub(1)).for_each(|k| tri(&mut d, r[0], r[k], r[k + 1], cull)),
                19 => r.chunks_exact(4).for_each(|q| {
                    tri(&mut d, q[0], q[1], q[2], cull);
                    tri(&mut d, q[0], q[2], q[3], cull);
                }),
                20 => (0..r.len().saturating_sub(3)).step_by(2).for_each(|k| {
                    tri(&mut d, r[k], r[k + 1], r[k + 3], cull);
                    tri(&mut d, r[k], r[k + 3], r[k + 2], cull);
                }),
                _ => {}
            }
        }
        // Rectangles, points et lignes : élargis en deux triangles.
        let pos = &o.pos;
        match prim {
            17 => {
                for q in ind.chunks_exact(3) {
                    let i = [q[0], q[1], q[2]].map(|x| x as usize);
                    if i.iter().any(|&x| x >= pos.len()) {
                        continue;
                    }
                    // Quatrième sommet : v1 + v2 - v0.
                    let mix = |a: [f32; 4], b: [f32; 4], c: [f32; 4]| -> [f32; 4] { std::array::from_fn(|k| b[k] + c[k] - a[k]) };
                    let p = mix(pos[i[0]], pos[i[1]], pos[i[2]]);
                    let extra: Vec<[f32; 4]> = (0..n).map(|k| mix(d.params[i[0] * n + k], d.params[i[1] * n + k], d.params[i[2] * n + k])).collect();
                    let m = d.verts.len() as u32;
                    d.verts.push(project(p));
                    d.params.extend(extra);
                    push_tri(&mut d, [q[0], q[1], q[2]], no_cull, offs);
                    push_tri(&mut d, [m, q[2], q[1]], no_cull, offs);
                }
            }
            1 => {
                let ps = self.r(0x2_8A00);
                for &i in ind {
                    let i = i as usize;
                    if i >= pos.len() || pos[i][3] <= 0.0 {
                        continue;
                    }
                    let (hh, hw) = match o.size.get(i) {
                        Some(&s) => (s / 2.0, s / 2.0),
                        None => ((ps & 0xFFFF) as f32 / 16.0, (ps >> 16) as f32 / 16.0),
                    };
                    let v = d.verts[i];
                    self_quad(&mut d, i, [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)].map(|(x, y)| [v.p[0] + x, v.p[1] + y, v.p[2], v.p[3]]), [i; 4], st, no_cull, offs);
                }
            }
            2 | 3 | 18 => {
                let w = ((self.r(0x2_8A08) & 0xFFFF) as f32 / 8.0).max(1.0) / 2.0;
                let seg = |d: &mut Draw, a: u32, b: u32| {
                    let (a, b) = (a as usize, b as usize);
                    if a >= pos.len() || b >= pos.len() || pos[a][3] <= 0.0 || pos[b][3] <= 0.0 {
                        return;
                    }
                    let (p, q) = (d.verts[a].p, d.verts[b].p);
                    // Épaississement selon l'axe mineur.
                    let (dx, dy) = if (q[0] - p[0]).abs() >= (q[1] - p[1]).abs() { (0.0, w) } else { (w, 0.0) };
                    self_quad(d, a, [[p[0] - dx, p[1] - dy, p[2], p[3]], [q[0] - dx, q[1] - dy, q[2], q[3]], [q[0] + dx, q[1] + dy, q[2], q[3]], [p[0] + dx, p[1] + dy, p[2], p[3]]], [a, b, b, a], st, no_cull, offs);
                };
                if prim == 2 {
                    ind.chunks_exact(2).for_each(|s| seg(&mut d, s[0], s[1]));
                } else {
                    for r in ind.split(|&i| i == u32::MAX) {
                        r.windows(2).for_each(|s| seg(&mut d, s[0], s[1]));
                        if prim == 18 && r.len() > 2 {
                            seg(&mut d, r[r.len() - 1], r[0]);
                        }
                    }
                }
            }
            _ => {}
        }
        self.stats.tris += d.flat.as_ref().map_or(d.tris.len(), |f| f.len()) as u64;
        self.scratch.codes = codes;
        self.scratch.pos = o.pos;
        if let Some(tris) = d.flat.take() {
            if !tris.is_empty() {
                self.hw_draw(&d, &tris);
            }
            self.scratch.tris = tris;
        } else if !d.tris.is_empty() {
            self.queue.push(d);
            return;
        }
        (self.scratch.verts, self.scratch.params) = (d.verts, d.params);
    }

    // --- Dessin par le processeur graphique ---

    /// Disposition des constantes d'un nuanceur de pixels (gardée par microcode).
    fn layout(&mut self, ps: Option<&Arc<Shader>>) -> Result<Arc<Layout>, String> {
        let h = ps.map_or(0, |s| s.hash);
        if let Some(l) = self.layouts.get(&h) {
            return l.clone();
        }
        let l = match ps {
            Some(s) => wgsl::layout(&s.program).map(Arc::new),
            None => wgsl::layout(&isa::Program::default()).map(Arc::new),
        };
        self.layouts.insert(h, l.clone());
        l
    }

    /// Texture d'un nuanceur de pixels pour le processeur graphique : (texture, dimension).
    fn hw_texture(&mut self, mem: &Mem, d: Desc) -> Result<(TexRef, u32), String> {
        let a = if tile::is_macro(d.mode) { d.base & !0x700 } else { d.base };
        let (bits, block) = tex::bpp(d.format);
        let single = d.level.1 == 0 && matches!(d.dim, 1 | 5 | 0);
        let found = self.surfs.iter().position(|s| s.base == a && s.l.mode == d.mode && s.l.bpp == bits && block == 1 && s.l.pitch == d.pitch && d.h as usize <= s.t.h && s.slice == d.slice.0 && d.slice.0 == d.slice.1);
        if let (Some(k), true) = (found, single) {
            // Surface dessinée, lue telle quelle si le format est le même.
            let t = &self.surfs[k].t;
            let plain = |n: u32| matches!(n, tex::UNORM | tex::SRGB);
            let same = !t.depth && t.format == d.format && d.w as usize <= t.w && (tex::comps(d.format).1 || plain(d.num) && plain(t.num));
            if same {
                if let Some(g) = self.on_gpu(k) {
                    if let Some(r) = self.hw.as_ref().unwrap().surf_ref(&g, d.w, d.h, d.num == tex::SRGB) {
                        return Ok((r, if d.dim == 5 { 1 } else { d.dim }));
                    }
                }
            }
        }
        let t = self.texture(mem, d);
        let dim = t.dim;
        self.hw.as_mut().unwrap().texture(&t).map(|r| (r, dim)).ok_or_else(|| "texture en volume ou entière".to_string())
    }

    /// Prépare le dessin par le processeur graphique ; Err : ce réglage reste au dessin logiciel.
    /// `fixed` : partie fixe du plan d'avant, si l'état est le même.
    fn hw_plan(&mut self, mem: &Mem, st: &State, ci: &[usize], di: Option<usize>, fixed: Option<Arc<PlanFixed>>) -> Result<HwPlan, String> {
        let fixed = match fixed {
            Some(x) => Ok(x),
            None => Err(self.plan_fixed(st, ci, di)?),
        };
        let lay = match &fixed {
            Ok(x) => x.lay.clone(),
            Err(x) => x.1.clone(),
        };
        if !self.queue.is_empty() {
            self.flush();
        }
        // Constantes et échantillonneurs, puis textures.
        let b = match &st.ps {
            Some(s) => {
                let s = s.clone();
                self.binds(mem, 0, &s.program, false)
            }
            None => Binds::default(),
        };
        let scale = self.hw.as_ref().unwrap().k;
        let mut uni = reuse(&mut self.scratch.uni);
        uni.resize(lay.total as usize * 4, 0);
        let (func, aref) = st.alpha.unwrap_or((7, 0.0));
        uni[..4].copy_from_slice(&[aref.to_bits(), func, scale, 0]);
        uni[4..6].copy_from_slice(&[st.z_range.0.to_bits(), st.z_range.1.to_bits()]);
        for (i, v) in b.loops.iter().take(32).enumerate() {
            uni[8 + i] = *v;
        }
        let mut texs: Vec<TexRef> = Vec::new();
        let mut info: Vec<Option<(TexRef, u32, [u32; 7])>> = Vec::new();
        for &res in &lay.texs {
            let i = ((0x3_8000 + res * 28 - REGS) >> 2) as usize;
            let r: [u32; 7] = self.regs[i..i + 7].try_into().unwrap();
            if r[6] >> 30 == 2 && r[2] != 0 {
                let (t, dim) = self.hw_texture(mem, Desc::from_regs(&r))?;
                texs.push(t.clone());
                info.push(Some((t, dim, r)));
            } else {
                texs.push(self.hw.as_ref().unwrap().dummy());
                info.push(None);
            }
        }
        let freeze = self.hw.as_ref().unwrap().pipes.freeze;
        let mut spec = Vec::new();
        if freeze {
            spec.reserve(lay.slots.len() + 1);
            spec.push(func as u64);
        }
        for (n, &(res, smp)) in lay.slots.iter().enumerate() {
            let k = lay.texs.iter().position(|x| *x == res).unwrap_or(0);
            let Some((t, dim, r)) = &info[k] else {
                if freeze {
                    spec.push(wgsl::frozen(None));
                }
                continue;
            };
            let d = Desc::from_regs(r);
            let s = b.samplers.get(smp as usize).copied().unwrap_or_default();
            let at = ((wgsl::SLOTS + wgsl::SLOT * n as u32) * 4) as usize;
            let flags = s.mag as u32 | (s.min as u32) << 1 | (s.mip & 3) << 2 | (s.zfilter as u32) << 4 | (dim & 7) << 8 | (s.compare & 7) << 12 | t.k << 16 | if t.levels == 1 { wgsl::ONE_LEVEL } else { 0 } | if t.d == 1 { wgsl::ONE_SLICE } else { 0 };
            let w: [u32; 24] = [t.w, t.h, t.d, t.levels, s.clamp[0], s.clamp[1], s.clamp[2], flags, s.lod[0].to_bits(), s.lod[1].to_bits(), s.lod[2].to_bits(), 0, s.border[0].to_bits(), s.border[1].to_bits(), s.border[2].to_bits(), s.border[3].to_bits(), r[4] >> 16 & 7, r[4] >> 19 & 7, r[4] >> 22 & 7, r[4] >> 25 & 7, d.level.0, d.level.1, d.slice.0, d.slice.1];
            uni[at..at + 24].copy_from_slice(&w);
            if freeze {
                spec.push(wgsl::frozen(Some(&w)));
            }
        }
        let at = lay.cfile_at as usize * 4;
        for (i, v) in b.cfile.iter().take(lay.cfile as usize * 4).enumerate() {
            uni[at + i] = *v;
        }
        for (k, &(at, n)) in lay.blocks.iter().enumerate() {
            if let Some(v) = b.blocks.get(k) {
                for (i, x) in v.iter().take(n as usize * 4).enumerate() {
                    uni[at as usize * 4 + i] = *x;
                }
            }
        }
        self.scratch.binds.push(b);
        // Cibles : sur le processeur graphique, à jour.
        let mut cs = Vec::new();
        for &k in ci {
            cs.push(self.on_gpu(k).ok_or("cible refusée")?);
        }
        let ds = match di {
            Some(k) => Some(self.on_gpu(k).ok_or("profondeur refusée")?),
            None => None,
        };
        if texs.iter().any(|t| t.surf.is_some_and(|id| cs.iter().any(|c| c.id == id))) {
            return Err("texture prise à la cible du dessin".into());
        }
        let fixed = match fixed {
            Ok(x) if x.fin && x.key.link.spec == spec => x,
            x => {
                let (mut key, sref, dims) = match x {
                    Ok(x) => (x.key.clone(), x.sref, x.dims),
                    Err((key, _, sref, dims)) => (key, sref, dims),
                };
                key.link.spec = spec;
                let (pipe, fin) = self.hw.as_mut().unwrap().pipes.best(&key, st.ps.as_ref(), &lay)?;
                Arc::new(PlanFixed { key, lay, pipe, fin, sref, dims })
            }
        };
        Ok(HwPlan { colors: cs, depth: ds, fixed, sh: st.ps.clone(), texs, uni })
    }

    /// Programme, formats et dispositions voulus par un état (le programme est demandé en dernier, voir `hw_plan`).
    #[allow(clippy::type_complexity)]
    fn plan_fixed(&mut self, st: &State, ci: &[usize], di: Option<usize>) -> Result<(pipes::Key, Arc<Layout>, u32, (u32, u32)), String> {
        use super::raster::Input;
        if st.rop != 0xCC && !ci.is_empty() {
            return Err("opération logique".into());
        }
        let mut dims = None;
        let mut colors = Vec::new();
        let mut outs = Vec::new();
        for (i, &k) in ci.iter().enumerate() {
            let t = &self.surfs[k].t;
            let (fmt, quant) = gfx::color_format(t.format, t.num).ok_or(format!("cible de format {} ({})", t.format, t.num))?;
            if st.swaps[i] != 0 {
                return Err("composantes permutées".into());
            }
            let b = pipes::blend_bits(&st.blends[i]);
            if b != 0 && (!gfx::blendable(fmt) || pipes::blend_state(b).is_err()) {
                return Err("mélange absent du matériel".into());
            }
            if *dims.get_or_insert((t.w, t.h)) != (t.w, t.h) {
                return Err("cibles de tailles différentes".into());
            }
            colors.push((fmt, b, st.masks[i] as u8 & 15));
            // L'arrondi sur 8 bits se fait dans le nuanceur, au demi supérieur comme le dessin logiciel (avant le mélange s'il y en a un).
            // Sur 10 bits sans mélange : arrondi dans le nuanceur aussi (celui du matériel a une tolérance).
            outs.push((st.out[i] as u8, if quant { 1 } else if fmt == wgpu::TextureFormat::Rgb10a2Unorm && b == 0 { 2 } else { 0 }));
        }
        let mut depth = None;
        let mut sref = 0;
        if let Some(k) = di {
            let t = &self.surfs[k].t;
            if *dims.get_or_insert((t.w, t.h)) != (t.w, t.h) {
                return Err("profondeur d'une autre taille".into());
            }
            let mut masks = 0;
            if let Some([f, b]) = &st.stencil {
                if (f.mask, f.write, f.refv) != (b.mask, b.write, b.refv) {
                    return Err("gabarit différent par face".into());
                }
                masks = f.mask as u32 | (f.write as u32) << 8;
                sref = f.refv as u32;
            }
            depth = Some((self.hw.as_ref().unwrap().depth_format(t.format), pipes::depth_bits(st), masks));
        }
        let dims = dims.ok_or("aucune cible")?;
        let lay = self.layout(st.ps.as_ref())?;
        let defaults = [[0.0; 4], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0; 4]];
        let inputs: Vec<u8> = st.inputs.iter().take(32).map(|i: &Input| match i.param {
            Some(_) => wgsl::IN_PARAM | if i.flat { wgsl::IN_FLAT } else { 0 } | if i.linear { wgsl::IN_LINEAR } else { 0 },
            None => defaults.iter().position(|d| *d == i.default).unwrap_or(0) as u8,
        }).collect();
        let link = Link { inputs, pos_gpr: st.pos_gpr.map(|r| (r & 127) as u8), face: st.face.map(|(r, c)| ((r & 127) as u8, (c & 3) as u8)), outs, alpha: st.alpha.is_some(), zmode: if st.z_export { 2 } else { 0 }, spec: Vec::new() };
        if link.varyings().len() > 14 {
            return Err("trop d'entrées interpolées".into());
        }
        let key = pipes::Key { ps: st.ps.as_ref().map_or(0, |s| s.hash), link, colors, depth };
        Ok((key, lay, sref, (dims.0 as u32, dims.1 as u32)))
    }

    /// Triangles d'un dessin, déjà à l'écran, donnés au processeur graphique.
    fn hw_draw(&mut self, d: &Draw, tris: &[Flat]) {
        let (Some(plan), Some(hw)) = (self.plan.as_mut(), self.hw.as_mut()) else { return };
        let st = &*d.st;
        let z_of = |t: &Flat, j: usize| d.verts[t.v[j] as usize].p[2] + t.offset;
        // Profondeur hors de l'intervalle : bornée par le nuanceur, comme le fait le dessin logiciel.
        let (lo, hi) = (st.z_range.0.max(0.0), st.z_range.1.min(1.0));
        let fixed = plan.fixed.clone();
        let mut key = std::borrow::Cow::Borrowed(&fixed.key);
        let mut pipe = fixed.pipe.clone();
        if key.link.zmode == 0 && tris.iter().any(|t| (0..3).any(|j| !(z_of(t, j) >= lo && z_of(t, j) <= hi))) {
            key.to_mut().link.zmode = 1;
            pipe = match hw.pipes.best(&key, plan.sh.as_ref(), &fixed.lay) {
                Ok((p, _)) => p,
                Err(_) => return,
            };
        }
        let var = key.link.varyings();
        let words = key.link.vertex_words();
        let (w, h) = (fixed.dims.0 as f32, fixed.dims.1 as f32);
        let mut v = reuse(&mut self.scratch.words);
        let mut ind = reuse(&mut self.scratch.tri);
        let slots: Vec<(usize, bool)> = var.iter().map(|(r, f)| (st.inputs[*r].param.unwrap_or(0) as usize, f & wgsl::IN_FLAT != 0)).collect();
        let zmode = key.link.zmode == 1;
        let mut put = |i: u32, first: u32, offset: f32| {
            let Vertex { p, q } = d.verts[i as usize];
            let cw = 1.0 / p[3];
            let (x, y) = (q[0] as f32 / 256.0 / w * 2.0 - 1.0, 1.0 - q[1] as f32 / 256.0 / h * 2.0);
            let z = p[2] + offset;
            let zc = if zmode { 0.5 } else { z };
            v.extend_from_slice(&[(x * cw).to_bits(), (y * cw).to_bits(), (zc * cw).to_bits(), cw.to_bits()]);
            for &(slot, flat) in &slots {
                let i = if flat { first } else { i } as usize * d.n + slot;
                v.extend_from_slice(&d.params.get(i).copied().unwrap_or([0.0; 4]).map(f32::to_bits));
            }
            if zmode {
                v.extend_from_slice(&[z.to_bits(), 0, 0, 0]);
            }
        };
        let offset = tris[0].offset;
        if d.verts.len() <= tris.len() * 3 && tris.iter().all(|t| t.offset == offset) {
            // Sommets partagés, envoyés une fois. Une entrée plate vaut celle du premier sommet du triangle, v[0].
            (0..d.verts.len() as u32).for_each(|i| put(i, i, offset));
            tris.iter().for_each(|t| ind.extend_from_slice(&t.v));
        } else {
            for t in tris {
                t.v.into_iter().for_each(|i| put(i, t.v[0], t.offset));
            }
            ind.extend(0..tris.len() as u32 * 3);
        }
        let sc = st.scissor.map(|v| v.max(0) as u32);
        hw.draw(gfx::Cmd { colors: &plan.colors, depth: plan.depth.as_ref(), pipe, texs: &plan.texs, uni: &plan.uni, verts: &v, inds: &ind, words, scissor: [sc[0], sc[1], sc[2].saturating_sub(sc[0]), sc[3].saturating_sub(sc[1])], sref: fixed.sref, bconst: st.blend_const });
        self.scratch.words = v;
        self.scratch.tri = ind;
    }
}

struct Out {
    pos: Vec<[f32; 4]>,
    params: Vec<[f32; 4]>,
    ring: Vec<Vec<[u32; 4]>>,
    size: Vec<f32>,
}

/// Distances aux plans : w, proche, lointain, marge de ±4 fois la zone de vue.
fn clip_planes(p: &[f32; 4], clip: u32) -> [f32; 8] {
    let [x, y, z, w] = *p;
    let near = if clip >> 26 & 1 != 0 { 1.0 } else if clip >> 19 & 1 != 0 { z } else { z + w };
    let far = if clip >> 27 & 1 != 0 { 1.0 } else { w - z };
    let m = 4.0 * w;
    [w - 1e-6, near, far, m - x, m + x, m - y, m + y, 1.0]
}
fn push_tri(d: &mut Draw, i: [u32; 3], cull: (bool, bool, bool), offs: [(f32, f32, f32); 2]) {
    if let Some(f) = &mut d.flat {
        f.extend(raster::setup_flat(&d.st, &d.verts, i, cull, offs));
        return;
    }
    let t: Option<Tri> = raster::setup(&d.st, &d.verts, i, cull, offs[0]);
    if let Some(t) = t {
        let t = if !t.front && offs[1] != offs[0] { raster::setup(&d.st, &d.verts, i, cull, offs[1]) } else { Some(t) };
        d.tris.extend(t);
    }
}
fn self_quad(d: &mut Draw, _i: usize, p: [[f32; 4]; 4], from: [usize; 4], st: &State, cull: (bool, bool, bool), offs: [(f32, f32, f32); 2]) {
    let m = d.verts.len() as u32;
    for (k, p) in p.into_iter().enumerate() {
        d.verts.push(Vertex::new(p));
        for j in 0..d.n {
            let mut v = d.params[from[k] * d.n + j];
            if st.inputs.iter().any(|x| x.sprite && x.param == Some(j as u8)) {
                v = [[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]][k];
            }
            d.params.push(v);
        }
    }
    push_tri(d, [m, m + 1, m + 2], cull, offs);
    push_tri(d, [m, m + 2, m + 3], cull, offs);
}
