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
pub const PW: usize = 52;
pub const SW: usize = 212;
/// Tuiles regroupées (4 mots chacune) à partir de ce mot de l'état.
pub const TILE_PACKED: usize = 180;
const TILE: u32 = 8;
/// Taille du tampon des textures agrandies par xBRZ (mots de 32 bits : 16 Mo).
const HIRES_WORDS: u32 = 4 << 20;
const NONE: u32 = 0xFFFF_FFFF;
/// Lignes natives couvertes par une image.
const ROWS: u32 = 480;

/// Image relue : adresse, premier pixel natif, nombre, octets par pixel, début dans les données lues.
struct Resolved {
    addr: u32,
    first: usize,
    n: usize,
    bpp: u32,
    at: usize,
}

/// Recopie lancée sans attendre : tampon de lecture et images, prête quand le processeur graphique a fini.
struct Pending {
    items: Vec<Resolved>,
    /// Octets relus, déposés par le fil de lecture.
    data: std::sync::Arc<(std::sync::Mutex<Option<Vec<u8>>>, std::sync::Condvar)>,
}

/// Travail du fil de lecture : attendre l'envoi, recopier le tampon (mémoire lente à lire pour le
/// processeur sur le téléphone, ~1 ms par recopie) en mémoire ordinaire, hors du fil de l'émulation.
struct ReadJob {
    buf: wgpu::Buffer,
    cap: u64,
    bytes: u64,
    index: Option<wgpu::SubmissionIndex>,
    data: std::sync::Arc<(std::sync::Mutex<Option<Vec<u8>>>, std::sync::Condvar)>,
}

struct GImg {
    /// Début dans l'arène (en pixels), largeur native, octets par pixel.
    off: u32,
    width: u32,
    bpp: u32,
    /// Dernière copie native connue (détecte ce que le processeur écrit en RDRAM).
    shadow: Vec<u8>,
    /// Dessinée depuis la dernière recopie en RDRAM.
    dirty: bool,
    /// Lignes natives dessinées depuis [début, fin) : seules relues.
    rows: (u32, u32),
    /// Écritures possibles en RDRAM (voir `epoch`) à la dernière comparaison avec la copie.
    synced: (u64, u64),
    /// Changée à chaque dessin ou report : l'image affichée n'est relue que si elle a changé.
    version: u64,
    /// Lignes comparées avec la RDRAM : jusqu'au bas de la plus grande découpe employée sur l'image (au-delà
    /// sont d'autres données, souvent changées : OoT reportait ainsi 40 lignes étrangères à chaque fois).
    hmax: u32,
}

/// Mesure sur le processeur graphique (N64_GPU_TIME) : horodatages autour des passes, lus après chaque
/// envoi (lent : pour les essais seulement). Durées : dessin, report, recopie, affichage.
struct Tq {
    set: wgpu::QuerySet,
    res: wgpu::Buffer,
    rb: wgpu::Buffer,
    next: std::cell::Cell<u32>,
    period: f32,
    t: std::cell::RefCell<[f64; 4]>,
}

/// Dessin par le rasteriseur du processeur graphique (voir rdp_gpu_hw.wgsl).
struct Hw {
    module: wgpu::ShaderModule,
    /// Groupe 0 du rendu (tampons des primitives, arène, paramètres) ; groupe 1 du repli (textures).
    layout: wgpu::BindGroupLayout,
    tex_layout: wgpu::BindGroupLayout,
    rpl: wgpu::PipelineLayout,
    pack: wgpu::ComputePipeline,
    /// Recopie et affichage tirés des textures (plus récentes que l'arène) : pas de repli.
    resolve_tex: wgpu::ComputePipeline,
    present_tex: wgpu::ComputePipeline,
    /// Dépliages : sans profondeur ; avec profondeur : couleur et profondeur, couleur seule, profondeur seule.
    unpack: wgpu::RenderPipeline,
    unpack_cz: wgpu::RenderPipeline,
    unpack_c: wgpu::RenderPipeline,
    unpack_d: wgpu::RenderPipeline,
    /// Remplissage écrit dans la texture de profondeur (effacement de la profondeur dessiné en couleur).
    fill_z: wgpu::RenderPipeline,
    unpack_dz: wgpu::RenderPipeline,
    /// Pixels changés par le processeur reportés dans les textures de couleur et de profondeur.
    upload_c: wgpu::RenderPipeline,
    upload_z: wgpu::RenderPipeline,
    /// Programmes par réglages (23e mot : avec profondeur) ; ceux des parties précédentes sont créés d'avance au
    /// premier emploi d'une échelle qui s'en sert.
    variants: HashMap<[u32; 23], wgpu::RenderPipeline>,
    prebuilt: std::sync::Arc<std::sync::Mutex<HashMap<[u32; 23], wgpu::RenderPipeline>>>,
    keys_path: Option<std::path::PathBuf>,
    known: Vec<[u32; 23]>,
    asked: bool,
    /// Textures de chaque image (par adresse) : elles font foi tant qu'elles ont des zones pas repliées.
    imgs: HashMap<u32, HwImg>,
    /// Textures d'une case (groupe du repli quand une des deux manque).
    dummy: (wgpu::TextureView, wgpu::TextureView),
    bg: Option<wgpu::BindGroup>,
}

/// État d'une texture d'image : à jour (sinon dépliée de l'arène au prochain emploi) et zone dessinée
/// pas encore repliée dans l'arène.
#[derive(Default, Clone, Copy)]
struct Rep {
    valid: bool,
    dirty: Option<(u32, u32, u32, u32)>,
}

struct HwImg {
    /// Place dans l'arène et taille (pixels fins) des textures ; refaites si l'image change.
    off: u32,
    w: u32,
    h: u32,
    color: Option<wgpu::TextureView>,
    depth: Option<wgpu::TextureView>,
    c: Rep,
    z: Rep,
}

const HW_MIN_K: u32 = 3;
const HW_COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const HW_DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;
const HW_FEATURES: wgpu::Features = wgpu::Features::DUAL_SOURCE_BLENDING.union(wgpu::Features::CLIP_DISTANCES).union(wgpu::Features::DEPTH_CLIP_CONTROL);

pub struct GpuRdp {
    hw: Option<Hw>,
    tq: Option<Tq>,
    instance: wgpu::Instance,
    fixed: crate::gpu_cache::Shared,
    adapter: wgpu::Adapter,
    /// Affichage sur le processeur graphique (créé à la demande de l'application) : l'image affichée
    /// n'est plus relue.
    pub view: Option<std::sync::Arc<crate::gpu_view::GpuView>>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    module: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    /// Programmes de dessin spécialisés, par réglages (voir `variant_key`).
    variants: HashMap<[u32; 22], wgpu::ComputePipeline>,
    /// Programmes déjà employés par ce jeu (fichier du dossier du jeu), créés d'avance par un fil au
    /// lancement : sans eux, chaque premier emploi coûtait 3 à 10 ms (cache du pilote chaud) à l'image.
    prebuilt: std::sync::Arc<std::sync::Mutex<HashMap<[u32; 22], wgpu::ComputePipeline>>>,
    keys_path: Option<std::path::PathBuf>,
    keys_new: bool,
    /// Réglages lus de la liste (certains peut-être pas encore créés).
    known: Vec<[u32; 22]>,
    resolve: wgpu::ComputePipeline,
    upload: wgpu::ComputePipeline,
    present: wgpu::ComputePipeline,
    arena: wgpu::Buffer,
    /// Textures des rectangles agrandies par xBRZ (lissage des images 2D) : tampon gardé, rempli à la suite
    /// (pixels 0xAABBGGRR), et emplacement de chacune selon son contenu ; vidé quand il est plein.
    hires: wgpu::Buffer,
    hires_at: HashMap<u64, u32>,
    hires_next: u32,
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
    st_runs: u64,
    st_launched: u64,
    /// Pixels écrits par le processeur reportés en haute résolution, et pixels recopiés écartés (changés).
    st_up: std::cell::Cell<u64>,
    st_skip: std::cell::Cell<u64>,
    /// Comparaisons d'une image avec sa copie (sync_in), lignes changées.
    st_cmp: (u64, u64),
    /// Bas de la découpe (lignes) déjà comparé pour le segment courant.
    seg_h: u32,
    /// Tampons gardés : primitives, états, TMEM, listes, paramètres ; et leur groupe de liaisons.
    pool: [Option<(wgpu::Buffer, u64)>; 5],
    pool_bg: Option<wgpu::BindGroup>,
    /// Cache des programmes compilés, son fichier, et s'il a des programmes nouveaux à écrire.
    pcache: Option<wgpu::PipelineCache>,
    cache_path: Option<std::path::PathBuf>,
    cache_new: bool,
    /// Premier et dernier programmes nouveaux pas encore écrits : le cache est écrit pendant la partie,
    /// 2 s après le dernier ou 10 s après le premier (un arrêt brutal de l'application, sans pause, le
    /// perdait).
    new_at: Option<(std::time::Instant, std::time::Instant)>,
    /// Dernier segment gardé pour partir avec l'image affichée (un envoi au lieu de deux) ; vrai : il attend.
    hold: bool,
    waiting: std::cell::Cell<bool>,
    readback: std::cell::RefCell<(wgpu::Buffer, u64)>,
    pending: std::collections::VecDeque<Pending>,
    /// Compteur des écritures possibles en RDRAM (instructions du processeur + écritures du runtime et
    /// des DMA) au début de la liste en cours ; 0 : inconnu (toujours comparer).
    pub epoch: u64,
    /// Recopies écrites en RDRAM (compte).
    applied: u64,
    /// Tampons de lecture des recopies, réutilisés : créés en cours de partie, ils tombaient sur le
    /// téléphone dans une mémoire que le processeur ne met pas en cache (lecture ~10 % du temps).
    rb_pool: std::sync::Arc<std::sync::Mutex<Vec<(wgpu::Buffer, u64)>>>,
    /// Copies lues rendues après usage, reprises par le fil de lecture : une copie neuve de ~300 Ko
    /// à chaque recopie coûtait autant en fautes de page qu'en lecture.
    vec_pool: std::sync::Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    /// Travail enregistré mais pas encore envoyé (reports de pixels) : part avec l'envoi suivant, un
    /// envoi coûtant un appel au noyau.
    held: std::cell::RefCell<Vec<wgpu::CommandBuffer>>,
    reader: std::sync::mpsc::Sender<ReadJob>,
    /// Image demandée à la trame précédente (tampon de lecture, envoi, taille).
    shown: Option<(wgpu::Buffer, Option<wgpu::SubmissionIndex>, u32, u32)>,
    n_sync: u64,
    /// Dernière image affichée demandée (adresse, version, origine, taille, facteur) et dernière lue.
    shown_key: Option<(u32, u64, u32, u32, u32, u32)>,
    last_frame: Option<(Vec<u32>, u32, u32)>,
    t_compile: std::time::Duration,
    t_copy: std::cell::Cell<std::time::Duration>,
}

/// Ligne de mesure : journal d'Android (étiquette romcloud-emu), sortie d'erreur ailleurs.
fn log_line(s: &str) {
    #[cfg(target_os = "android")]
    {
        #[link(name = "log")]
        extern "C" {
            fn __android_log_write(prio: i32, tag: *const std::ffi::c_char, text: *const std::ffi::c_char) -> i32;
        }
        let tag = std::ffi::CString::new("romcloud-emu").unwrap();
        if let Ok(text) = std::ffi::CString::new(s) {
            // SAFETY : chaînes terminées par un zéro, valables pendant l'appel.
            unsafe { __android_log_write(4, tag.as_ptr(), text.as_ptr()) };
        }
    }
    #[cfg(not(target_os = "android"))]
    eprintln!("{s}");
}

fn u32s(b: &[u8]) -> u32 {
    match b.len() {
        4 => u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
        _ => u16::from_be_bytes([b[0], b[1]]) as u32,
    }
}

impl GpuRdp {
    /// Processeur graphique et nuanceurs ; None (avec la raison) si l'appareil n'en a pas d'utilisable.
    /// `dir` : dossier du jeu, où les programmes compilés sont gardés d'une partie à l'autre.
    pub fn new(k: u32, dir: Option<&std::path::Path>) -> Result<GpuRdp, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12;
        // Pilote Vulkan fourni (Turnip) : RCE_VULKAN_DRIVER = chemin de sa bibliothèque ; celui du système
        // s'il ne se charge pas.
        let instance = match std::env::var("RCE_VULKAN_DRIVER") {
            Ok(path) if !path.is_empty() => crate::vk_driver::instance(&path).unwrap_or_else(|e| {
                log_line(&format!("pilote Vulkan {path} : {e} ; pilote du système"));
                wgpu::Instance::new(desc)
            }),
            _ => wgpu::Instance::new(desc),
        };
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("aucun processeur graphique : {e}"))?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        // Programmes compilés gardés sur disque (Vulkan) : leur création coûte ~130 ms chacun sur le
        // téléphone la première fois.
        let cache_ok = adapter.features().contains(wgpu::Features::PIPELINE_CACHE);
        let time_ok = std::env::var_os("N64_GPU_TIME").is_some() && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        // Rasteriseur matériel si le processeur graphique a ce qu'il faut (deux sources de mélange, distances
        // de découpe, profondeur bornée) ; sinon (ou N64_HWRAST=0) le dessin par nuanceur de calcul.
        let hw_ok = std::env::var("N64_HWRAST").map_or(true, |v| v != "0") && adapter.features().contains(HW_FEATURES);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rdp"),
            required_limits: limits.clone(),
            required_features: (if cache_ok { wgpu::Features::PIPELINE_CACHE } else { wgpu::Features::empty() }) | (if time_ok { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() }) | if hw_ok { HW_FEATURES } else { wgpu::Features::empty() },
            ..Default::default()
        }))
        .map_err(|e| format!("processeur graphique refusé : {e}"))?;
        // Nom du fichier : processeur graphique et pilote (wgpu ne distingue que le premier : le pilote du
        // système et Turnip écrasaient alors le cache l'un de l'autre, et tout était recompilé).
        let cache_path = match (cache_ok, dir, wgpu::util::pipeline_cache_key(&info)) {
            (true, Some(d), Some(key)) => Some(d.join(format!("{key}_{:08x}", crate::jit::hash_fast(format!("{}|{}", info.driver, info.driver_info).as_bytes()) as u32))),
            _ => None,
        };
        // Ancien nom (sans le pilote) : retiré.
        if let (Some(d), Some(key)) = (dir, wgpu::util::pipeline_cache_key(&info)) {
            let _ = std::fs::remove_file(d.join(key));
        }
        let pcache = cache_path.as_ref().map(|p| {
            let data = std::fs::read(p).ok();
            // SAFETY : données écrites par `get_data` d'un cache précédent (ou rien) ; repli sur un cache
            // vide si elles ne conviennent pas.
            unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("rdp"), data: data.as_deref(), fallback: true }) }
        });
        let fixed = crate::gpu_cache::open(&device, &info, dir, "rdp");
        let module = crate::gpu_cache::module(&device, wgpu::ShaderModuleDescriptor {
            label: Some("rdp"),
            source: wgpu::ShaderSource::Wgsl(include_str!("rdp_gpu.wgsl").into()),
        });
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            // Paramètres (binding 6) : un tampon pour toutes les suites, lu à un décalage pour chacune.
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: binding == 6, min_binding_size: if binding == 6 { wgpu::BufferSize::new(64) } else { None } },
            count: None,
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rdp"),
            entries: &[entry(0, ro), entry(1, ro), entry(2, ro), entry(3, ro), entry(4, rw), entry(5, rw), entry(6, wgpu::BufferBindingType::Uniform), entry(7, rw), entry(8, ro)],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("rdp"), bind_group_layouts: &[Some(&layout)], ..Default::default() });
        let pipe = |name: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: crate::gpu_cache::of(&fixed),
            })
        };
        let (resolve, upload, present) = (pipe("resolve"), pipe("upload"), pipe("present"));
        let hw = if hw_ok { Some(Hw::new(&device, &layout, &fixed, dir)) } else { None };
        crate::gpu_cache::save(&fixed);
        // Programmes employés aux parties précédentes : créés d'avance (fil à part, pendant le démarrage du jeu).
        let keys_path = dir.map(|d| d.join("programmes-rdp.bin"));
        let prebuilt = std::sync::Arc::new(std::sync::Mutex::new(HashMap::new()));
        let known: Vec<[u32; 22]> = read_keys(keys_path.as_deref());
        {
            let (dev, m, l, c) = (device.clone(), module.clone(), pl.clone(), pcache.clone());
            prebuild(known.clone(), prebuilt.clone(), move |k| make_variant(&dev, &l, &m, c.as_ref(), k));
        }
        // Arène des images : autant que le processeur graphique le permet (256 Mo au plus).
        let max = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size).min(256 << 20);
        let arena_px = (max / 4) as u32 & !31;
        let hires = device.create_buffer(&wgpu::BufferDescriptor { label: Some("xbrz"), size: HIRES_WORDS as u64 * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let arena = device.create_buffer(&wgpu::BufferDescriptor { label: Some("arène"), size: arena_px as u64 * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        // Lecture : créée en premier, 8 Mo (agrandie au besoin).
        // Créés au démarrage, comme le tampon de lecture immédiate (mémoire mise en cache).
        let rb_pool = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(wgpu::Buffer, u64)>::new()));
        let vec_pool = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Vec<u8>>::new()));
        let (reader, jobs) = std::sync::mpsc::channel::<ReadJob>();
        {
            let device = device.clone();
            let pool = rb_pool.clone();
            let vpool = vec_pool.clone();
            std::thread::Builder::new()
                .name("lecture n64".into())
                .spawn(move || {
                    for j in jobs {
                        let _ = device.poll(wgpu::PollType::Wait { submission_index: j.index, timeout: None });
                        let slice = j.buf.slice(..j.bytes);
                        let mut v = vpool.lock().unwrap().pop().unwrap_or_default();
                        v.clear();
                        match slice.get_mapped_range() {
                            Ok(view) => v.extend_from_slice(&view),
                            Err(_) => v.resize(j.bytes as usize, 0),
                        }
                        j.buf.unmap();
                        {
                            let mut p = pool.lock().unwrap();
                            if p.len() < 8 {
                                p.push((j.buf, j.cap));
                            }
                        }
                        *j.data.0.lock().unwrap() = Some(v);
                        j.data.1.notify_all();
                    }
                })
                .map_err(|e| e.to_string())?;
        }
        let readback = device.create_buffer(&wgpu::BufferDescriptor { label: Some("lecture"), size: 8 << 20, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let touched = device.create_buffer(&wgpu::BufferDescriptor { label: Some("dessinés"), size: (arena_px as u64 / 32) * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let tq = time_ok.then(|| Tq {
            set: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("mesure"), ty: wgpu::QueryType::Timestamp, count: 128 }),
            res: device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }),
            rb: device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
            next: Default::default(),
            period: queue.get_timestamp_period(),
            t: Default::default(),
        });
        Ok(GpuRdp {
            hw,
            tq,
            instance,
            fixed,
            adapter,
            view: None,
            device,
            queue,
            layout,
            module,
            pipeline_layout: pl,
            variants: HashMap::new(),
            prebuilt,
            keys_path,
            keys_new: false,
            known,
            resolve,
            upload,
            present,
            arena,
            hires,
            hires_at: HashMap::new(),
            hires_next: 0,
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
            name: format!("{} ({:?}, {} {})", info.name, info.backend, info.driver, info.driver_info),
            prof: Default::default(),
            prof_n: [0; 4],
            t_wait: Default::default(),
            st_prims: 0,
            st_entries: 0,
            st_tiles: 0,
            st_maxlist: 0,
            st_launched: 0,
            st_up: Default::default(),
            st_skip: Default::default(),
            st_cmp: (0, 0),
            seg_h: 0,
            st_runs: 0,
            pool: Default::default(),
            pool_bg: None,
            pcache,
            cache_path,
            cache_new: false,
            new_at: None,
            hold: false,
            waiting: Default::default(),
            readback: std::cell::RefCell::new((readback, 8 << 20)),
            pending: std::collections::VecDeque::new(),
            epoch: 0,
            applied: 0,
            rb_pool,
            vec_pool,
            held: std::cell::RefCell::new(Vec::new()),
            reader,
            shown: None,
            n_sync: 0,
            shown_key: None,
            last_frame: None,
            t_compile: Default::default(),
            t_copy: Default::default(),
        })
    }

    /// Statistiques (téléphone, ou N64_PROF_GPU), aussi écrites à la sauvegarde (fin de partie).
    fn log_stats(&self) {
        if cfg!(target_os = "android") || std::env::var_os("N64_PROF_GPU").is_some() {
            log_line(&format!(
                "programmes : {} créés en {:.2} s ; primitives {} en {} suites ; entrées {} ; tuiles non vides {} sur {} lancées (moyenne {:.1}, plus longue {}) ; GPU : envois {} en {:.2} s, attente {:.2} s, lecture {:.2} s, recopies {} (dont {} immédiates) en {:.2} s, affichages {} en {:.2} s ; pixels reportés {}, recopiés écartés {}, comparaisons {} ({} lignes changées){}",
                self.variants.len(), self.t_compile.as_secs_f64(), self.st_prims, self.st_runs, self.st_entries, self.st_tiles, self.st_launched, self.st_entries as f64 / self.st_tiles.max(1) as f64, self.st_maxlist,
                self.prof_n[0], self.prof[0].as_secs_f64(), self.t_wait.get().as_secs_f64(), self.t_copy.get().as_secs_f64(), self.prof_n[2], self.n_sync, self.prof[2].as_secs_f64(), self.prof_n[3], self.prof[3].as_secs_f64(), self.st_up.get(), self.st_skip.get(), self.st_cmp.0, self.st_cmp.1,
                self.tq.as_ref().map(|t| { let v = t.t.borrow(); format!(" ; mesuré sur le processeur graphique : dessin {:.2} s, report {:.2} s, recopie {:.2} s, affichage {:.2} s", v[0], v[1], v[2], v[3]) }).unwrap_or_default()
            ));
        }
    }

    /// Listes des réglages (dessin par calcul, dessin matériel) : ceux de cette partie et des précédentes.
    fn key_files(&self) -> Vec<(std::path::PathBuf, Vec<u8>)> {
        let mut v = Vec::new();
        if let Some(p) = &self.keys_path {
            v.push((p.clone(), key_bytes(self.variants.keys().chain(&self.known))));
        }
        if let Some((h, p)) = self.hw.as_ref().and_then(|h| Some((h, h.keys_path.as_ref()?))) {
            let mut keys: Vec<[u32; 23]> = h.variants.keys().copied().collect();
            keys.extend(&h.known);
            if !keys.is_empty() {
                v.push((p.clone(), key_bytes(keys.iter())));
            }
        }
        v
    }

    /// Programmes compilés nouveaux écrits dans le dossier du jeu.
    pub fn save_cache(&mut self) {
        self.log_stats();
        if self.keys_new {
            for (p, d) in self.key_files() {
                let _ = std::fs::write(p, d);
            }
            self.keys_new = false;
        }
        if !self.cache_new {
            return;
        }
        if let (Some(c), Some(p)) = (&self.pcache, &self.cache_path) {
            if let Some(data) = c.get_data() {
                let _ = std::fs::write(p, data);
            }
        }
        self.cache_new = false;
    }

    /// Comme `save_cache`, fichiers écrits par un fil à part (le cache fait quelques mégaoctets).
    fn save_cache_background(&mut self) {
        let mut files: Vec<(std::path::PathBuf, Vec<u8>)> = Vec::new();
        if self.keys_new {
            files.extend(self.key_files());
            self.keys_new = false;
        }
        if self.cache_new {
            if let (Some(c), Some(p)) = (&self.pcache, &self.cache_path) {
                if let Some(data) = c.get_data() {
                    files.push((p.clone(), data));
                }
            }
            self.cache_new = false;
        }
        if !files.is_empty() {
            let _ = std::thread::Builder::new().name("cache rdp".into()).spawn(move || {
                for (p, d) in files {
                    // Écrit à côté puis renommé : jamais de fichier à moitié écrit.
                    let tmp = p.with_extension("tmp2");
                    if std::fs::write(&tmp, &d).is_ok() {
                        let _ = std::fs::rename(&tmp, &p);
                    }
                }
            });
        }
    }

    /// Résolution interne changée : les images sont refaites (reprises de la RDRAM).
    pub fn set_scale(&mut self, k: u32) {
        if k.max(1) != self.k {
            self.k = k.max(1);
            self.images.clear();
            if let Some(h) = self.hw.as_mut() {
                h.imgs.clear();
                // Dessin matériel bientôt employé : programmes des parties précédentes créés d'avance.
                if self.k >= HW_MIN_K && !std::mem::replace(&mut h.asked, true) {
                    let (dev, m, l, c) = (self.device.clone(), h.module.clone(), h.rpl.clone(), self.pcache.clone());
                    prebuild(h.known.clone(), h.prebuilt.clone(), move |k| make_hw(&dev, &m, &l, c.as_ref(), k));
                }
            }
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
            entries: &[
                e(0, bufs[0]),
                e(1, bufs[1]),
                e(2, bufs[2]),
                e(3, bufs[3]),
                e(4, &self.arena),
                e(5, &self.touched),
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: params, offset: 0, size: wgpu::BufferSize::new(64) }) },
                e(7, io),
                e(8, &self.hires),
            ],
        })
    }

    /// Réglages qui choisissent le programme de dessin d'une primitive : sélecteurs du combineur, modes,
    /// genres de texels des tuiles t et t + 1 (si texturée), genre et drapeaux de la primitive.
    fn variant_key(prim: &[u32], state: &[u32]) -> [u32; 22] {
        let mut k = [0u32; 22];
        k[..16].copy_from_slice(&state[..16]);
        k[16] = state[16];
        k[17] = state[17];
        let pkind = prim[0];
        // Couleur, texture, profondeur ; 32 : relief des textures (triangles éclairés par une lumière du jeu).
        let flags = prim[1] & (7 | 32 | 64 | 128);
        let textured = pkind == 1 || (pkind == 0 && flags & 2 != 0);
        if textured {
            let tile = ((prim[1] >> 8) & 7) as usize;
            let tlut_on = (state[17] >> 15) & 1 != 0;
            let kind = |t: usize| -> u32 {
                let f = &state[44 + t * 17..];
                match (f[0], f[1]) {
                    (0, 2) => 0,
                    (0, 3) => 1,
                    (2, 0) => 2,
                    (_, 0) if tlut_on => 2,
                    (2, 1) => 3,
                    (3, 0) => 4,
                    (3, 1) => 5,
                    (3, 2) => 6,
                    (4, 0) => 7,
                    (4, 1) | (2, _) => {
                        if tlut_on {
                            3
                        } else {
                            8
                        }
                    }
                    (_, 1) => 8,
                    _ => 0,
                }
            };
            k[18] = kind(tile);
            k[19] = kind((tile + 1) & 7);
        }
        k[20] = pkind;
        k[21] = flags;
        k
    }

    /// Données écrites dans le tampon gardé `i` (recréé plus grand s'il le faut : vrai alors).
    fn pool_write(&mut self, i: usize, data: &[u32], usage: wgpu::BufferUsages) -> bool {
        let bytes = (data.len().max(1) * 4) as u64;
        let mut grown = false;
        if self.pool[i].as_ref().is_none_or(|(_, cap)| *cap < bytes) {
            let cap = bytes.next_power_of_two().max(4096);
            let b = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: cap, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            self.pool[i] = Some((b, cap));
            grown = true;
        }
        if !data.is_empty() {
            // Le segment gardé lit l'ancien contenu.
            self.kick();
            self.queue.write_buffer(&self.pool[i].as_ref().unwrap().0, 0, bytemuck::cast_slice(data));
        }
        grown
    }

    /// Programmes de dessin pour ces réglages : créés d'avance, ou maintenant (tous à la fois, par plusieurs
    /// fils : une scène nouvelle en demande des dizaines).
    fn variants_of(&mut self, keys: &[[u32; 22]]) -> Vec<wgpu::ComputePipeline> {
        let (d, l, m, c) = (&self.device, &self.pipeline_layout, &self.module, self.pcache.as_ref());
        if gather(&mut self.variants, &self.prebuilt, keys, &|k| make_variant(d, l, m, c, k)) {
            self.new_programs();
        }
        keys.iter().map(|k| self.variants[k].clone()).collect()
    }

    /// Programmes nouveaux : leur liste et le cache sont à écrire.
    fn new_programs(&mut self) {
        self.cache_new = true;
        self.keys_new = true;
        let now = std::time::Instant::now();
        self.new_at = Some((self.new_at.map_or(now, |t| t.0), now));
    }

    fn params(&self, v: [u32; 16]) -> wgpu::Buffer {
        let mut w = [0u32; 64];
        w[..16].copy_from_slice(&v);
        self.buf(&w, wgpu::BufferUsages::UNIFORM)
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
            if let Some(h) = self.hw.as_mut() {
                h.imgs.clear();
            }
            self.next_off = 0;
        }
        let off = self.next_off;
        self.next_off += size;
        self.images.insert(addr, GImg { off, width, bpp, shadow: vec![0xA5; (width * ROWS * bpp) as usize], dirty: false, rows: (u32::MAX, 0), version: 0, synced: (u64::MAX, 0), hmax: 0 });
        off
    }

    /// Pixels de l'image que le processeur a changés en RDRAM depuis la dernière recopie : reportés.
    fn sync_in(&mut self, addr: u32, rdram: &[u8], h: u32) {
        let (off, width, bpp, from, to) = {
            let i = self.images.get_mut(&addr).unwrap();
            // Rien n'a pu écrire en RDRAM depuis la dernière comparaison (même liste, ou ni processeur
            // ni DMA entre-temps) : rien à reporter, sauf les lignes qu'une découpe plus grande ajoute.
            // (Recopies appliquées comptées aussi : une image qui en recouvre une autre change avec elle.)
            let key = (self.epoch, self.applied);
            let h = h.clamp(1, ROWS);
            let from = if self.epoch != 0 && i.synced == key { i.hmax } else { 0 };
            i.synced = key;
            i.hmax = i.hmax.max(h);
            if from >= i.hmax {
                return;
            }
            (i.off, i.width, i.bpp, from as usize, i.hmax as usize)
        };
        let mask = rdram.len() - 1;
        let row_bytes = (width * bpp) as usize;
        let img = self.images.get_mut(&addr).unwrap();
        // Lignes changées d'abord : seules elles sont reportées (le jeu n'en écrit souvent que quelques-unes ;
        // préparer et envoyer toute l'image coûtait cher).
        let changed: Vec<usize> = (from..to)
            .filter(|&r| {
                let src = addr as usize + r * row_bytes;
                let sh = &img.shadow[r * row_bytes..(r + 1) * row_bytes];
                !(src + row_bytes <= rdram.len() && rdram[src..src + row_bytes] == *sh)
            })
            .collect();
        self.st_cmp.0 += 1;
        self.st_cmp.1 += changed.len() as u64;
        let (Some(&r0), Some(&r1)) = (changed.first(), changed.last()) else { return };
        let img = self.images.get_mut(&addr).unwrap();
        let nrows = (r1 - r0 + 1) as u32;
        let mut io: Vec<u32> = vec![0; (width * nrows * 2) as usize];
        for &r in &changed {
            let src = addr as usize + r * row_bytes;
            let sh = &mut img.shadow[r * row_bytes..(r + 1) * row_bytes];
            for x in 0..width as usize {
                let b = bpp as usize;
                let mut px = [0u8; 4];
                for (j, v) in px.iter_mut().enumerate().take(b) {
                    *v = rdram[(src + x * b + j) & mask];
                }
                if sh[x * b..x * b + b] != px[..b] {
                    sh[x * b..x * b + b].copy_from_slice(&px[..b]);
                    let i = (r - r0) * width as usize + x;
                    io[2 * i] = u32s(&px[..b]);
                    io[2 * i + 1] = 1;
                    self.st_up.set(self.st_up.get() + 1);
                }
            }
        }
        if let Some(im) = self.images.get_mut(&addr) {
            im.version += 1;
        }
        let k = self.k;
        let (gx, gy, line) = Self::groups(width * nrows);
        let params = self.params([off, width * k, (bpp == 4) as u32, NONE, k, width, nrows, 0, 0, 0, r0 as u32, 0, line, 0, 0, 0]);
        let iob = self.buf(&io, wgpu::BufferUsages::STORAGE);
        let empty = self.buf(&[], wgpu::BufferUsages::STORAGE);
        let bg = self.bind([&empty, &empty, &empty, &empty, &empty], &params, &iob);
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&self.cpd());
            pass.set_pipeline(&self.upload);
            pass.set_bind_group(0, &bg, &[0]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        // Rasteriseur matériel : les mêmes pixels reportés dans les textures à jour de l'image (elles restent
        // à jour : ni repli ni dépliage).
        if let Some(e) = self.hw.as_ref().and_then(|h| h.imgs.get(&addr)).filter(|e| e.off == off) {
            let hw = self.hw.as_ref().unwrap();
            fn ent(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
            }
            let rbg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &hw.layout,
                entries: &[
                    ent(0, &empty),
                    ent(1, &empty),
                    ent(2, &empty),
                    ent(4, &self.arena),
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &params, offset: 0, size: wgpu::BufferSize::new(64) }) },
                    ent(7, &iob),
                    ent(8, &self.hires),
                ],
            });
            let (iw, ih) = (e.w, e.h);
            let (y0, y1) = ((r0 as u32 * k).min(ih), ((r1 as u32 + 1) * k).min(ih));
            for (view, depth) in [(e.color.as_ref().filter(|_| e.c.valid), false), (e.depth.as_ref().filter(|_| e.z.valid), true)] {
                let Some(view) = view else { continue };
                if y1 <= y0 {
                    continue;
                }
                let ca = [Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })];
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("report dans la texture"),
                    color_attachments: if depth { &[] } else { &ca },
                    depth_stencil_attachment: depth.then(|| wgpu::RenderPassDepthStencilAttachment { view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(if depth { &hw.upload_z } else { &hw.upload_c });
                pass.set_bind_group(0, &rbg, &[0]);
                pass.set_viewport(0.0, 0.0, iw as f32, ih as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, y0, iw, y1 - y0);
                pass.draw(0..3, 0..1);
            }
        }
        if self.tq.is_some() {
            self.tq_end(&mut enc);
            self.submit(enc.finish());
            self.tq_collect(1);
        } else {
            self.held.borrow_mut().push(enc.finish());
        }
    }

    /// Envoi de `cb`, précédé du travail gardé.
    fn submit(&self, cb: wgpu::CommandBuffer) -> Option<wgpu::SubmissionIndex> {
        if self.hold {
            self.held.borrow_mut().push(cb);
            self.waiting.set(true);
            return None;
        }
        self.waiting.set(false);
        let mut v = std::mem::take(&mut *self.held.borrow_mut());
        v.push(cb);
        self.queue.submit(v)
    }
    /// Segment gardé envoyé, s'il y en a un.
    fn kick(&self) {
        if self.waiting.replace(false) {
            self.queue.submit(std::mem::take(&mut *self.held.borrow_mut()));
        }
    }

    /// Début d'une primitive sur l'image `color` (adresse, largeur, octets) et la profondeur `z` ; le
    /// segment change si les images changent.
    pub fn target(&mut self, color: (u32, u32, u32), z: Option<u32>, rdram: &[u8], h: u32) {
        if self.seg != Some((color.0, z)) {
            self.flush();
            self.image(color.0, color.1, color.2);
            self.sync_in(color.0, rdram, h);
            if let Some(za) = z {
                self.image(za, color.1, 2);
                self.sync_in(za, rdram, h);
            }
            self.seg = Some((color.0, z));
            self.seg_h = h;
        } else if h > self.seg_h {
            // Découpe agrandie : lignes de plus comparées (les primitives d'avant n'y dessinent pas).
            self.sync_in(color.0, rdram, h);
            if let Some(za) = z {
                self.sync_in(za, rdram, h);
            }
            self.seg_h = h;
        }
        if let Some(i) = self.images.get_mut(&color.0) {
            i.dirty = true;
            i.version += 1;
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

    /// Texture agrandie (xBRZ) pour ce contenu (empreinte `key`, `make` la calcule) : son emplacement dans
    /// le tampon des textures agrandies, ou None si elle ne tient pas.
    pub fn hires(&mut self, key: u64, len: usize, make: impl FnOnce() -> Vec<u32>) -> Option<u32> {
        if let Some(&at) = self.hires_at.get(&key) {
            return Some(at);
        }
        if len > HIRES_WORDS as usize / 4 {
            return None;
        }
        if self.hires_next as usize + len > HIRES_WORDS as usize {
            // Plein : les dessins en attente lisent encore les anciennes, envoyés d'abord.
            self.flush();
            self.hires_at.clear();
            self.hires_next = 0;
        }
        let data = make();
        let at = self.hires_next;
        self.queue.write_buffer(&self.hires, at as u64 * 4, bytemuck::cast_slice(&data));
        self.hires_next += data.len() as u32;
        self.hires_at.insert(key, at);
        Some(at)
    }

    /// Primitive (PW mots) et son rectangle englobant en pixels natifs [x0, x1) × [y0, y1).
    pub fn prim(&mut self, words: &[u32], bbox: (i32, i32, i32, i32)) {
        if bbox.0 >= bbox.2 || bbox.1 >= bbox.3 {
            return;
        }
        self.prims.extend_from_slice(words);
        self.boxes.push(bbox);
        // Lignes dessinées des images du segment.
        if let Some((c, z)) = self.seg {
            let (y0, y1) = (bbox.1.max(0) as u32, (bbox.3.max(0) as u32).min(ROWS));
            for a in [Some(c), z].into_iter().flatten() {
                if let Some(i) = self.images.get_mut(&a) {
                    i.rows = (i.rows.0.min(y0), i.rows.1.max(y1));
                }
            }
        }
    }

    /// Segment en cours envoyé au processeur graphique.
    pub fn flush(&mut self) {
        if self.new_at.is_some_and(|t| t.1.elapsed().as_secs() >= 2 || t.0.elapsed().as_secs() >= 10) {
            self.new_at = None;
            self.save_cache_background();
        }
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
        let tw = width.div_ceil(TILE);
        let th = ROWS.div_ceil(TILE);
        let clampb = |b: &(i32, i32, i32, i32)| {
            let x0 = (b.0.max(0) as u32) / TILE;
            let y0 = (b.1.max(0) as u32) / TILE;
            let x1 = ((b.2.max(0) as u32).min(width) + TILE - 1) / TILE;
            let y1 = ((b.3.max(0) as u32).min(ROWS) + TILE - 1) / TILE;
            (x0, y0, x1.min(tw), y1.min(th))
        };
        // Suites de primitives consécutives d'un même programme : (début, fin, clé).
        let n = self.boxes.len();
        let mut runs: Vec<(usize, usize, [u32; 22])> = Vec::new();
        for i in 0..n {
            let pw = &self.prims[i * PW..(i + 1) * PW];
            let si = pw[2] as usize;
            let key = Self::variant_key(pw, &self.states[si * SW..(si + 1) * SW]);
            match runs.last_mut() {
                Some(r) if r.2 == key => r.1 = i + 1,
                _ => runs.push((i, i + 1, key)),
            }
        }
        // Rasteriseur matériel à partir de ×3 : en dessous, son coût fixe par segment (passes de rendu,
        // textures entières chargées et rangées) dépasse ce qu'il fait gagner (téléphone, OoT ×1/×2 : +10 %,
        // ×3 : −41 %, ×4 : −50 %).
        if self.hw.is_some() && self.k >= HW_MIN_K {
            self.flush_hw(caddr, z, coff, width, bpp, zoff, &runs);
            self.prims.clear();
            self.states.clear();
            self.tmems.clear();
            self.boxes.clear();
            return;
        }
        // Pour chaque suite : rectangle de tuiles, listes des tuiles (dans un seul tampon), paramètres.
        let k = self.k;
        let mut bins: Vec<u32> = Vec::new();
        let mut params: Vec<u32> = Vec::new();
        let mut dispatch: Vec<(u32, u32, [u32; 22])> = Vec::new();
        let mut tiles: Vec<u32> = Vec::new();
        let mut tstart: Vec<usize> = Vec::new();
        for (a, b, key) in &runs {
            let (mut rx0, mut ry0, mut rx1, mut ry1) = (u32::MAX, u32::MAX, 0, 0);
            for bx in &self.boxes[*a..*b] {
                let (x0, y0, x1, y1) = clampb(bx);
                if x0 < x1 && y0 < y1 {
                    rx0 = rx0.min(x0);
                    ry0 = ry0.min(y0);
                    rx1 = rx1.max(x1);
                    ry1 = ry1.max(y1);
                }
            }
            if rx0 >= rx1 || ry0 >= ry1 {
                continue;
            }
            let (rw, rh) = (rx1 - rx0, ry1 - ry0);
            self.st_launched += (rw * rh) as u64;
            let nt = (rw * rh) as usize;
            let mut counts = vec![0u32; nt];
            // Tuiles de chaque primitive : celles de son rectangle englobant, sauf (triangles) celles que
            // le triangle ne peut pas toucher (grands triangles : beaucoup de tuiles de la boîte hors du
            // triangle, dont chaque fil calculait les bords pour rien). Gardées pour le remplissage.
            tiles.clear();
            tstart.clear();
            for pi in *a..*b {
                tstart.push(tiles.len());
                let (x0, y0, x1, y1) = clampb(&self.boxes[pi]);
                let pw = &self.prims[pi * PW..(pi + 1) * PW];
                let tri = pw[0] == 0 && (x1 - x0) * (y1 - y0) > 2;
                for ty in y0..y1 {
                    let span = if tri { tri_rows(pw, (ty * TILE) as f32, ((ty + 1) * TILE) as f32) } else { Some((f32::MIN, f32::MAX)) };
                    let Some((lo, hi)) = span else { continue };
                    for tx in x0..x1 {
                        if lo < ((tx + 1) * TILE) as f32 + 1.0 && hi > (tx * TILE) as f32 - 1.0 {
                            let t = (ty - ry0) * rw + tx - rx0;
                            counts[t as usize] += 1;
                            tiles.push(t);
                        }
                    }
                }
            }
            tstart.push(tiles.len());
            let base = bins.len();
            let mut acc = (base + nt + 1) as u32;
            bins.resize(base + nt + 1, 0);
            for (t, c) in counts.iter().enumerate() {
                bins[base + t] = acc;
                acc += c;
            }
            bins[base + nt] = acc;
            let mut fill: Vec<u32> = bins[base..base + nt].to_vec();
            bins.resize(acc as usize, 0);
            for (j, pi) in (*a..*b).enumerate() {
                for &t in &tiles[tstart[j]..tstart[j + 1]] {
                    let t = t as usize;
                    bins[fill[t] as usize] = pi as u32;
                    fill[t] += 1;
                }
            }
            self.st_entries += (acc as usize - (base + nt + 1)) as u64;
            self.st_tiles += counts.iter().filter(|&&c| c > 0).count() as u64;
            self.st_maxlist = self.st_maxlist.max(*counts.iter().max().unwrap_or(&0) as u64);
            // Paramètres de la suite, alignés sur 256 octets (décalage dynamique).
            let mut v = [0u32; 64];
            v[..16].copy_from_slice(&[coff, width * k, (bpp == 4) as u32, zoff, k, width, ROWS, rw, rh, 0, 0, 0, 0, rx0, ry0, base as u32]);
            params.extend_from_slice(&v);
            dispatch.push((rw, rh, *key));
        }
        self.st_prims += n as u64;
        self.st_runs += dispatch.len() as u64;
        if !dispatch.is_empty() {
            let tc = std::time::Instant::now();
            let keys: Vec<[u32; 22]> = dispatch.iter().map(|d| d.2).collect();
            let pipes = self.variants_of(&keys);
            self.t_compile += tc.elapsed();
            // Tampons gardés d'un envoi à l'autre (agrandis au besoin) : en créer à chaque envoi coûtait
            // cher sur le téléphone.
            // Rectangle de chaque primitive en pixels fins (mots 48 à 51) : découpe exacte (comme le
            // nuanceur la calculait, état lu à chaque pixel) ∩ largeur de l'image ∩ rectangle englobant.
            self.clip_words(n);
            let prims = std::mem::take(&mut self.prims);
            let states = std::mem::take(&mut self.states);
            let tmems = std::mem::take(&mut self.tmems);
            let mut grown = false;
            grown |= self.pool_write(0, &prims, wgpu::BufferUsages::STORAGE);
            grown |= self.pool_write(1, &states, wgpu::BufferUsages::STORAGE);
            grown |= self.pool_write(2, &tmems, wgpu::BufferUsages::STORAGE);
            grown |= self.pool_write(3, &bins, wgpu::BufferUsages::STORAGE);
            grown |= self.pool_write(4, &params, wgpu::BufferUsages::UNIFORM);
            self.prims = prims;
            self.states = states;
            self.tmems = tmems;
            if grown || self.pool_bg.is_none() {
                let b = |i: usize| self.pool[i].as_ref().unwrap().0.clone();
                let (pb, sb, tb, bb, parb) = (b(0), b(1), b(2), b(3), b(4));
                let iob = self.buf(&[], wgpu::BufferUsages::STORAGE);
                self.pool_bg = Some(self.bind([&pb, &sb, &tb, &bb, &iob], &parb, &iob));
            }
            let bg = self.pool_bg.clone().unwrap();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&self.cpd());
                pass.set_bind_group(0, &bg, &[0]);
                for (i, (rw, rh, _)) in dispatch.iter().enumerate() {
                    pass.set_pipeline(&pipes[i]);
                    pass.set_bind_group(0, &bg, &[(i * 256) as u32]);
                    pass.dispatch_workgroups(*rw * k, (*rh * k * 8).div_ceil(16), 1);
                }
            }
            self.tq_end(&mut enc);
            self.submit(enc.finish());
            self.tq_collect(0);
        }
        self.prims.clear();
        self.states.clear();
        self.tmems.clear();
        self.boxes.clear();
    }

    /// Rectangle de chaque primitive en pixels fins (mots 48 à 51) : découpe exacte ∩ largeur de l'image ∩
    /// rectangle englobant.
    fn clip_words(&mut self, n: usize) {
        let ki = self.k as i32;
        for i in 0..n {
            let si = self.prims[i * PW + 2] as usize;
            let st = &self.states[si * SW..(si + 1) * SW];
            let (xh, yh, xl, yl) = (st[40] as i32, st[41] as i32, st[42] as i32, st[43] as i32);
            let b = self.boxes[i];
            let x0 = ((xh * ki) >> 2).max(b.0 * ki);
            let y0 = ((yh * ki) >> 2).max(b.1 * ki);
            let x1 = ((xl * ki) >> 2).min(st[38] as i32 * ki).min(b.2 * ki);
            let y1 = ((yl * ki) >> 2).min(b.3 * ki);
            self.prims[i * PW + 48..i * PW + 52].copy_from_slice(&[x0 as u32, y0 as u32, x1 as u32, y1 as u32]);
        }
    }

    /// Textures de l'image `addr` (créées au besoin, refaites si l'image a changé de place ou de taille).
    fn hw_img(&mut self, addr: u32, depth: bool) {
        let Some(img) = self.images.get(&addr) else { return };
        let (off, w, h) = (img.off, img.width * self.k, ROWS * self.k);
        let device = self.device.clone();
        let hw = self.hw.as_mut().unwrap();
        let e = hw.imgs.entry(addr).or_insert(HwImg { off, w, h, color: None, depth: None, c: Rep::default(), z: Rep::default() });
        if e.off != off || e.w != w || e.h != h {
            *e = HwImg { off, w, h, color: None, depth: None, c: Rep::default(), z: Rep::default() };
        }
        if depth && e.depth.is_none() {
            e.depth = Some(hw_texture(&device, HW_DEPTH, w, h));
            e.z = Rep::default();
        }
        if !depth && e.color.is_none() {
            e.color = Some(hw_texture(&device, HW_COLOR, w, h));
            e.c = Rep::default();
        }
    }

    /// Zones dessinées des textures de ces images repliées dans l'arène (avant toute lecture de l'arène).
    fn hw_pack_submit(&mut self, addrs: &[u32]) {
        if self.hw.is_none() {
            return;
        }
        let mut enc: Option<wgpu::CommandEncoder> = None;
        for &addr in addrs {
            for depth in [false, true] {
                self.hw_pack(&mut enc, addr, depth);
            }
        }
        if let Some(enc) = enc {
            self.submit(enc.finish());
        }
    }

    /// Repli de la texture de couleur (ou de profondeur) de l'image si elle a une zone dessinée ; l'autre
    /// texture de l'image n'est alors plus à jour (même mémoire).
    fn hw_pack(&mut self, enc: &mut Option<wgpu::CommandEncoder>, addr: u32, depth: bool) {
        let Some(img) = self.images.get(&addr) else { return };
        let (off, width, bpp) = (img.off, img.width, img.bpp);
        let k = self.k;
        let hw = self.hw.as_mut().unwrap();
        let Some(e) = hw.imgs.get_mut(&addr) else { return };
        if e.off != off {
            return;
        }
        let rep = if depth { &mut e.z } else { &mut e.c };
        let Some((x0, y0, x1, y1)) = rep.dirty.take() else { return };
        if depth {
            e.c.valid = false;
        } else {
            e.z.valid = false;
        }
        let cv = if depth { None } else { e.color.clone() };
        let dv = if depth { e.depth.clone() } else { None };
        let iw = width * k;
        let (w, h) = (x1 - x0, y1 - y0);
        let params = self.params([if depth { NONE } else { off }, iw, (bpp == 4) as u32, if depth { off } else { NONE }, k, width, ROWS, 0, 0, x0, y0, w, 0, h, 0, 0]);
        let empty = self.buf(&[], wgpu::BufferUsages::STORAGE);
        let io = self.buf(&[], wgpu::BufferUsages::STORAGE);
        let bg0 = self.bind([&empty, &empty, &empty, &empty, &empty], &params, &io);
        let hw = self.hw.as_ref().unwrap();
        let bg1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &hw.tex_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(cv.as_ref().unwrap_or(&hw.dummy.0)) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(dv.as_ref().unwrap_or(&hw.dummy.1)) },
            ],
        });
        let enc = enc.get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&hw.pack);
        pass.set_bind_group(0, &bg0, &[0]);
        pass.set_bind_group(1, &bg1, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }

    /// Texture de l'image plus récente que l'arène (zone dessinée pas repliée) : (profondeur ?, groupe 1 du
    /// repli qui la lit) ; None si l'arène est à jour.
    fn hw_source(&self, addr: u32) -> Option<(bool, wgpu::BindGroup)> {
        let hw = self.hw.as_ref()?;
        let e = hw.imgs.get(&addr)?;
        if self.images.get(&addr).is_none_or(|i| i.off != e.off) {
            return None;
        }
        let depth = if e.c.dirty.is_some() { false } else if e.z.dirty.is_some() { true } else { return None };
        let cv = if depth { &hw.dummy.0 } else { e.color.as_ref()? };
        let dv = if depth { e.depth.as_ref()? } else { &hw.dummy.1 };
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &hw.tex_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(cv) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(dv) }],
        });
        Some((depth, bg))
    }

    /// Segment dessiné par le rasteriseur matériel dans les textures de l'image (et de la profondeur),
    /// dépliées de l'arène seulement si elles ne sont pas à jour ; repli dans l'arène remis à plus tard.
    fn flush_hw(&mut self, caddr: u32, za: Option<u32>, coff: u32, width: u32, bpp: u32, zoff: u32, runs: &[(usize, usize, [u32; 22])]) {
        let n = self.boxes.len();
        let k = self.k;
        self.clip_words(n);
        let (iw, ih) = (width * k, ROWS * k);
        let (mut rx0, mut ry0, mut rx1, mut ry1) = (iw, ih, 0u32, 0u32);
        for i in 0..n {
            let w = &self.prims[i * PW + 48..i * PW + 52];
            let (x0, y0) = ((w[0] as i32).max(0) as u32, (w[1] as i32).max(0) as u32);
            let (x1, y1) = ((w[2] as i32).clamp(0, iw as i32) as u32, (w[3] as i32).clamp(0, ih as i32) as u32);
            if x0 < x1 && y0 < y1 {
                rx0 = rx0.min(x0);
                ry0 = ry0.min(y0);
                rx1 = rx1.max(x1);
                ry1 = ry1.max(y1);
            }
        }
        self.st_prims += n as u64;
        self.st_runs += runs.len() as u64;
        if rx0 >= rx1 || ry0 >= ry1 {
            return;
        }
        let (rw, rh) = (rx1 - rx0, ry1 - ry0);
        let has_z = za.is_some() && zoff != NONE;
        // Remplissages seuls sur une image déjà employée comme profondeur : écrits dans sa texture de
        // profondeur (sinon chaque effacement faisait replier la profondeur et déplier la couleur, et l'inverse).
        let fill_only = bpp == 2 && !has_z && runs.iter().all(|r| r.2[20] == 2 && (r.2[17] >> 20) & 3 == 3);
        if fill_only && self.hw.as_ref().unwrap().imgs.get(&caddr).is_some_and(|e| e.depth.is_some()) {
            self.hw_fill_z(caddr, coff, width, bpp, runs, (rx0, ry0, rx1, ry1));
            return;
        }
        // L'autre texture de chaque image (même mémoire) repliée d'abord si elle a des zones dessinées.
        self.hw_pack_submit_one(caddr, true);
        if let Some(za) = za.filter(|_| has_z) {
            self.hw_pack_submit_one(za, false);
        }
        self.hw_img(caddr, false);
        if let Some(za) = za.filter(|_| has_z) {
            self.hw_img(za, true);
        }
        let mut v = [0u32; 64];
        v[..16].copy_from_slice(&[coff, iw, (bpp == 4) as u32, zoff, k, width, ROWS, iw, ih, 0, 0, iw, 0, ih, 0, 0]);
        let prims = std::mem::take(&mut self.prims);
        let states = std::mem::take(&mut self.states);
        let tmems = std::mem::take(&mut self.tmems);
        let mut grown = false;
        grown |= self.pool_write(0, &prims, wgpu::BufferUsages::STORAGE);
        grown |= self.pool_write(1, &states, wgpu::BufferUsages::STORAGE);
        grown |= self.pool_write(2, &tmems, wgpu::BufferUsages::STORAGE);
        grown |= self.pool_write(3, &[], wgpu::BufferUsages::STORAGE);
        grown |= self.pool_write(4, &v, wgpu::BufferUsages::UNIFORM);
        self.prims = prims;
        self.states = states;
        self.tmems = tmems;
        if grown || self.pool_bg.is_none() || self.hw.as_ref().unwrap().bg.is_none() {
            self.hw_bind_groups();
        }
        let tc = std::time::Instant::now();
        let keys: Vec<[u32; 23]> = runs.iter().map(|r| std::array::from_fn(|i| if i < 22 { r.2[i] } else { has_z as u32 })).collect();
        let (d, c) = (&self.device, self.pcache.as_ref());
        let hw = self.hw.as_mut().unwrap();
        let (m, l) = (&hw.module, &hw.rpl);
        let new = gather(&mut hw.variants, &hw.prebuilt, &keys, &|k| make_hw(d, m, l, c, k));
        let pipes: Vec<wgpu::RenderPipeline> = keys.iter().map(|k| hw.variants[k].clone()).collect();
        if new {
            self.new_programs();
        }
        self.t_compile += tc.elapsed();
        let hw = self.hw.as_ref().unwrap();
        let ci = &hw.imgs[&caddr];
        let cview = ci.color.clone().unwrap();
        let c_need = !ci.c.valid;
        let (dview, z_need) = match za.filter(|_| has_z) {
            Some(za) => {
                let zi = &hw.imgs[&za];
                (zi.depth.clone(), !zi.z.valid)
            }
            None => (None, false),
        };
        let rbg = hw.bg.as_ref().unwrap();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dessin matériel"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &cview,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: dview.as_ref().map(|dv| wgpu::RenderPassDepthStencilAttachment {
                    view: dv,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, rbg, &[0]);
            pass.set_viewport(0.0, 0.0, iw as f32, ih as f32, 0.0, 1.0);
            // Textures pas à jour : toute l'image dépliée de l'arène.
            if c_need || z_need {
                pass.set_pipeline(match (has_z, c_need, z_need) {
                    (false, _, _) => &hw.unpack,
                    (true, true, true) => &hw.unpack_cz,
                    (true, true, false) => &hw.unpack_c,
                    _ => &hw.unpack_d,
                });
                pass.draw(0..3, 0..1);
            }
            pass.set_scissor_rect(rx0, ry0, rw, rh);
            for (i, (a, b, _)) in runs.iter().enumerate() {
                pass.set_pipeline(&pipes[i]);
                pass.draw(0..12, *a as u32..*b as u32);
            }
        }
        self.tq_end(&mut enc);
        self.submit(enc.finish());
        self.tq_collect(0);
        let region = (rx0, ry0, rx1, ry1);
        let union = |d: Option<(u32, u32, u32, u32)>| Some(d.map_or(region, |d| (d.0.min(rx0), d.1.min(ry0), d.2.max(rx1), d.3.max(ry1))));
        let hw = self.hw.as_mut().unwrap();
        let ci = hw.imgs.get_mut(&caddr).unwrap();
        ci.c.valid = true;
        ci.c.dirty = union(ci.c.dirty);
        if let Some(za) = za.filter(|_| has_z) {
            let zi = hw.imgs.get_mut(&za).unwrap();
            zi.z.valid = true;
            zi.z.dirty = union(zi.z.dirty);
        }
    }

    /// Segment de remplissages écrit dans la texture de profondeur de l'image (voir `flush_hw`).
    fn hw_fill_z(&mut self, addr: u32, off: u32, width: u32, bpp: u32, runs: &[(usize, usize, [u32; 22])], region: (u32, u32, u32, u32)) {
        let k = self.k;
        let (iw, ih) = (width * k, ROWS * k);
        // Couleur dessinée et pas repliée : repliée d'abord (la profondeur sera alors dépliée).
        self.hw_pack_submit_one(addr, false);
        self.hw_img(addr, true);
        let mut v = [0u32; 64];
        v[..16].copy_from_slice(&[off, iw, (bpp == 4) as u32, off, k, width, ROWS, iw, ih, 0, 0, iw, 0, ih, 0, 0]);
        let prims = std::mem::take(&mut self.prims);
        let states = std::mem::take(&mut self.states);
        let tmems = std::mem::take(&mut self.tmems);
        let mut grown = false;
        grown |= self.pool_write(0, &prims, wgpu::BufferUsages::STORAGE);
        grown |= self.pool_write(1, &states, wgpu::BufferUsages::STORAGE);
        grown |= self.pool_write(2, &tmems, wgpu::BufferUsages::STORAGE);
        grown |= self.pool_write(3, &[], wgpu::BufferUsages::STORAGE);
        grown |= self.pool_write(4, &v, wgpu::BufferUsages::UNIFORM);
        self.prims = prims;
        self.states = states;
        self.tmems = tmems;
        if grown || self.pool_bg.is_none() || self.hw.as_ref().unwrap().bg.is_none() {
            self.hw_bind_groups();
        }
        let hw = self.hw.as_ref().unwrap();
        let e = &hw.imgs[&addr];
        let dview = e.depth.clone().unwrap();
        let z_need = !e.z.valid;
        let (rx0, ry0, rx1, ry1) = region;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("remplissage de la profondeur"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &dview, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, hw.bg.as_ref().unwrap(), &[0]);
            pass.set_viewport(0.0, 0.0, iw as f32, ih as f32, 0.0, 1.0);
            // Profondeur pas à jour (couleur repliée ci-dessus) : toute l'image dépliée d'abord.
            if z_need {
                pass.set_pipeline(&hw.unpack_dz);
                pass.draw(0..3, 0..1);
            }
            pass.set_pipeline(&hw.fill_z);
            pass.set_scissor_rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
            for (a, b, _) in runs {
                pass.draw(0..12, *a as u32..*b as u32);
            }
        }
        self.submit(enc.finish());
        let hw = self.hw.as_mut().unwrap();
        let e = hw.imgs.get_mut(&addr).unwrap();
        e.z.valid = true;
        e.z.dirty = Some(e.z.dirty.map_or(region, |d| (d.0.min(rx0), d.1.min(ry0), d.2.max(rx1), d.3.max(ry1))));
    }

    /// Groupes de liaison des tampons gardés (calcul et rendu), refaits quand un tampon a grandi.
    fn hw_bind_groups(&mut self) {
        let b = |i: usize| self.pool[i].as_ref().unwrap().0.clone();
        let (pb, sb, tb, bb, parb) = (b(0), b(1), b(2), b(3), b(4));
        let iob = self.buf(&[], wgpu::BufferUsages::STORAGE);
        let iob2 = self.buf(&[], wgpu::BufferUsages::STORAGE);
        self.pool_bg = Some(self.bind([&pb, &sb, &tb, &bb, &iob], &parb, &iob));
        fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let rbg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.hw.as_ref().unwrap().layout,
            entries: &[
                e(0, &pb),
                e(1, &sb),
                e(2, &tb),
                e(4, &self.arena),
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &parb, offset: 0, size: wgpu::BufferSize::new(64) }) },
                e(7, &iob2),
                e(8, &self.hires),
            ],
        });
        self.hw.as_mut().unwrap().bg = Some(rbg);
        }

    /// Repli d'une seule texture (couleur, ou profondeur si `depth`) de l'image, envoyé tout de suite.
    fn hw_pack_submit_one(&mut self, addr: u32, depth: bool) {
    let mut enc: Option<wgpu::CommandEncoder> = None;
    self.hw_pack(&mut enc, addr, depth);
    if let Some(enc) = enc {
        self.submit(enc.finish());
    }
    }

    /// Lecture d'un tampon du processeur graphique (attend la fin du travail en cours).
    fn read(&self, src: &wgpu::Buffer, bytes: u64, enc: wgpu::CommandEncoder) -> Vec<u32> {
        let mut enc = enc;
        // Tampon de lecture gardé (créé au démarrage, agrandi au besoin) : en créer un à chaque lecture le
        // plaçait, sur le téléphone, dans une mémoire que le processeur ne met pas en cache (lecture lente).
        {
            let mut rb = self.readback.borrow_mut();
            if rb.1 < bytes {
                let cap = bytes.next_power_of_two();
                *rb = (self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("lecture"), size: cap, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap);
            }
        }
        let dst = self.readback.borrow().0.clone();
        enc.copy_buffer_to_buffer(src, 0, &dst, 0, bytes);
        self.submit(enc.finish());
        let slice = dst.slice(..bytes);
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
        self.resolve_mode(rdram, true);
    }

    /// Comme `resolve`, sans attendre : les pixels arrivent en RDRAM dès que le processeur graphique a fini
    /// (au plus tard à la recopie suivante ou à l'image suivante du VI). Fin de liste : la console continue
    /// pendant que le processeur graphique dessine (attendre coûtait ~4 ms par liste sur le téléphone).
    pub fn resolve_async(&mut self, rdram: &mut [u8]) {
        // Essais (N64_RESOLVE_SYNC) : recopie attendue, résultat indépendant du temps réel.
        static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sync = *SYNC.get_or_init(|| std::env::var_os("N64_RESOLVE_SYNC").is_some());
        self.resolve_mode(rdram, sync);
    }

    fn resolve_mode(&mut self, rdram: &mut [u8], sync: bool) {
        self.flush();
        if sync {
            self.n_sync += 1;
        }
        let t0 = std::time::Instant::now();
        self.prof_n[2] += 1;
        // Les recopies en attente passent d'abord (dans l'ordre) ; toutes si celle-ci doit être immédiate.
        self.apply_ready(rdram, sync);
        self.resolve_inner(rdram, sync);
        self.prof[2] += t0.elapsed();
        if self.prof_n[2] % 500 == 0 {
            self.log_stats();
        }
    }

    fn resolve_inner(&mut self, rdram: &mut [u8], sync: bool) {
        let dirty: Vec<u32> = self.images.iter().filter(|(_, i)| i.dirty).map(|(a, _)| *a).collect();
        let k = self.k;
        // Toutes les images dans un tampon (régions alignées sur 256 octets), puis une seule lecture.
        let mut items: Vec<Resolved> = Vec::new();
        let mut total = 0u64;
        let mut work: Vec<(u32, u32, u32, u32, u32, u64, u64, u32)> = Vec::new();
        for addr in dirty {
            let (off, width, bpp, (r0, r1)) = {
                let i = self.images.get_mut(&addr).unwrap();
                i.dirty = false;
                let r = i.rows;
                i.rows = (u32::MAX, 0);
                (i.off, i.width, i.bpp, r)
            };
            if r0 >= r1 {
                continue;
            }
            let n = (width * (r1 - r0)) as u64;
            // 32 bits : deux mots par pixel ; 16 bits : deux pixels par mot.
            let bytes = if bpp == 4 { n * 8 } else { n.div_ceil(2) * 4 };
            work.push((off, width, bpp, r0, r1, total, bytes, addr));
            items.push(Resolved { addr, first: (r0 * width) as usize, n: n as usize, bpp, at: total as usize });
            total += bytes.div_ceil(256) * 256;
        }
        if items.is_empty() {
            return;
        }
        let iob = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: total, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&Default::default());
        let empty = self.buf(&[], wgpu::BufferUsages::STORAGE);
        for (off, width, bpp, r0, r1, at, bytes, addr) in work {
            let n = width * (r1 - r0);
            let (gx, gy, line) = Self::groups(if bpp == 4 { n } else { n.div_ceil(2) });
            // Rasteriseur matériel : texture plus récente que l'arène lue directement.
            let src = self.hw_source(addr);
            let params = self.params([off, width * k, (bpp == 4) as u32, NONE, k, width, r1 - r0, 0, 0, 0, r0, 0, line, 0, src.as_ref().map_or(0, |s| s.0 as u32), 0]);
            fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
            }
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.layout,
                entries: &[
                    e(0, &empty),
                    e(1, &empty),
                    e(2, &empty),
                    e(3, &empty),
                    e(4, &self.arena),
                    e(5, &self.touched),
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &params, offset: 0, size: wgpu::BufferSize::new(64) }) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &iob, offset: at, size: wgpu::BufferSize::new(bytes) }) },
                    e(8, &self.hires),
                ],
            });
            let mut pass = enc.begin_compute_pass(&self.cpd());
            match &src {
                Some((_, bg1)) => {
                    pass.set_pipeline(&self.hw.as_ref().unwrap().resolve_tex);
                    pass.set_bind_group(1, bg1, &[]);
                }
                None => pass.set_pipeline(&self.resolve),
            }
            pass.set_bind_group(0, &bg, &[0]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        self.tq_end(&mut enc);
        if sync {
            let out = self.read(&iob, total, enc);
            self.apply(&items, bytemuck::cast_slice(&out), rdram);
        } else {
            let pooled = {
                let mut p = self.rb_pool.lock().unwrap();
                p.iter().position(|b| b.1 >= total).map(|i| p.swap_remove(i))
            };
            let (dst, cap) = match pooled {
                Some(b) => b,
                None => {
                    let cap = total.next_power_of_two().max(1 << 16);
                    (self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("lecture"), size: cap, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap)
                }
            };
            enc.copy_buffer_to_buffer(&iob, 0, &dst, 0, total);
            let index = self.submit(enc.finish());
            dst.slice(..total).map_async(wgpu::MapMode::Read, |_| {});
            let data = std::sync::Arc::new((std::sync::Mutex::new(None), std::sync::Condvar::new()));
            let _ = self.reader.send(ReadJob { buf: dst, cap, bytes: total, index, data: data.clone() });
            self.pending.push_back(Pending { items, data });
        }
        self.tq_collect(2);
    }

    /// Pixels relus (valeur et drapeau, voir le nuanceur) écrits en RDRAM et dans les copies natives.
    fn apply(&mut self, items: &[Resolved], data: &[u8], rdram: &mut [u8]) {
        self.applied += 1;
        let mask = rdram.len() - 1;
        let owned: Vec<u32>;
        let words: &[u32] = match bytemuck::try_cast_slice(data) {
            Ok(w) => w,
            Err(_) => {
                owned = data.chunks_exact(4).map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect();
                &owned
            }
        };
        let mut skipped = 0u64;
        for it in items {
            let Some(img) = self.images.get_mut(&it.addr) else { continue };
            if img.bpp != it.bpp {
                continue;
            }
            let b = it.bpp as usize;
            let base = it.addr as usize + it.first * b;
            let end = base + it.n * b;
            let sh = &mut img.shadow[it.first * b..(it.first + it.n) * b];
            // Pixel changé en RDRAM depuis la dernière copie connue (le processeur l'a écrit après ce
            // dessin, pendant que la recopie était en route) : l'écriture la plus récente reste.
            let w0 = it.at / 4;
            if b == 2 && end <= rdram.len() {
                // Cas courant (16 bits, dans la RDRAM) : deux pixels par mot ; seuls ceux qui diffèrent de
                // la copie native ont été dessinés.
                let rd = &mut rdram[base..end];
                let w = &words[w0..w0 + it.n.div_ceil(2)];
                // Par 8 mots (16 pixels) : comparés d'un coup à la copie (octets de chaque pixel échangés),
                // sautés s'ils n'ont pas changé (cas le plus courant).
                let mut q = 0usize;
                while q < w.len() {
                    if q % 8 == 0 && 4 * (q + 8) <= sh.len() && q + 8 <= w.len() {
                        let mut be = [0u8; 32];
                        for (i, &x) in w[q..q + 8].iter().enumerate() {
                            let y = ((x & 0x00FF_00FF) << 8) | ((x >> 8) & 0x00FF_00FF);
                            be[4 * i..4 * i + 4].copy_from_slice(&y.to_le_bytes());
                        }
                        if sh[4 * q..4 * q + 32] == be {
                            q += 8;
                            continue;
                        }
                    }
                    let (pair, o) = (w[q], 4 * q);
                    q += 1;
                    let both = [(pair as u16).to_be_bytes(), ((pair >> 16) as u16).to_be_bytes()];
                    // Paire entière inchangée : rien à faire (cas le plus courant).
                    if o + 4 <= sh.len() && sh[o..o + 2] == both[0] && sh[o + 2..o + 4] == both[1] {
                        continue;
                    }
                    for (h, px) in both.iter().enumerate() {
                        let o = o + 2 * h;
                        if o + 2 > sh.len() || sh[o..o + 2] == *px {
                            continue;
                        }
                        if rd[o..o + 2] != sh[o..o + 2] {
                            skipped += 1;
                            continue;
                        }
                        rd[o..o + 2].copy_from_slice(px);
                        sh[o..o + 2].copy_from_slice(px);
                    }
                }
                continue;
            }
            for i in 0..it.n {
                let (hit, v) = if b == 4 {
                    (words[w0 + 2 * i + 1] != 0, words[w0 + 2 * i])
                } else {
                    let v = (words[w0 + i / 2] >> (16 * (i & 1))) & 0xFFFF;
                    (sh[2 * i..2 * i + 2] != (v as u16).to_be_bytes(), v)
                };
                if !hit {
                    continue;
                }
                let bytes = v.to_be_bytes();
                let px = if b == 4 { &bytes[..] } else { &bytes[2..] };
                let a = base + i * b;
                if (0..b).any(|j| rdram[(a + j) & mask] != sh[i * b + j]) {
                    skipped += 1;
                    continue;
                }
                for j in 0..b {
                    rdram[(a + j) & mask] = px[j];
                    sh[i * b + j] = px[j];
                }
            }
        }
        self.st_skip.set(self.st_skip.get() + skipped);
    }

    /// Recopies terminées écrites en RDRAM (dans l'ordre) ; `wait` : toutes, en attendant.
    pub fn apply_ready(&mut self, rdram: &mut [u8], wait: bool) {
        if self.pending.is_empty() {
            return;
        }
        let _ = self.device.poll(wgpu::PollType::Poll);
        while let Some(p) = self.pending.front() {
            let data = {
                let t0 = std::time::Instant::now();
                let mut g = p.data.0.lock().unwrap();
                if wait {
                    while g.is_none() {
                        g = p.data.1.wait(g).unwrap();
                    }
                }
                self.t_wait.set(self.t_wait.get() + t0.elapsed());
                match g.take() {
                    Some(d) => d,
                    None => break,
                }
            };
            let p = self.pending.pop_front().unwrap();
            let t1 = std::time::Instant::now();
            self.apply(&p.items, &data, rdram);
            let mut vp = self.vec_pool.lock().unwrap();
            if vp.len() < 8 {
                vp.push(data);
            }
            self.t_copy.set(self.t_copy.get() + t1.elapsed());
        }
    }

    /// Passe de calcul, horodatée en mode mesure.
    fn cpd(&self) -> wgpu::ComputePassDescriptor<'_> {
        match &self.tq {
            Some(t) if t.next.get() + 2 <= 128 => {
                let i = t.next.get();
                t.next.set(i + 2);
                wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: &t.set, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) }),
                }
            }
            _ => Default::default(),
        }
    }

    /// Horodatages des passes de `enc` recopiés pour la lecture (avant l'envoi).
    fn tq_end(&self, enc: &mut wgpu::CommandEncoder) {
        if let Some(t) = &self.tq {
            let n = t.next.get();
            if n > 0 {
                enc.resolve_query_set(&t.set, 0..n, &t.res, 0);
                enc.copy_buffer_to_buffer(&t.res, 0, &t.rb, 0, n as u64 * 8);
            }
        }
    }

    /// Après l'envoi : durées lues (attente) et ajoutées à la catégorie `cat`.
    fn tq_collect(&self, cat: usize) {
        let Some(t) = &self.tq else { return };
        let n = t.next.get() as usize;
        if n == 0 {
            return;
        }
        t.next.set(0);
        let sl = t.rb.slice(..n as u64 * 8);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(v) = sl.get_mapped_range() {
            let ts: &[u64] = bytemuck::cast_slice(&v);
            let mut ns = 0f64;
            for p in ts.chunks_exact(2) {
                ns += p[1].saturating_sub(p[0]) as f64 * t.period as f64;
            }
            t.t.borrow_mut()[cat] += ns / 1e9;
        }
        t.rb.unmap();
    }

    /// Affichage sur le processeur graphique (le même pour toute la partie).
    pub fn view(&mut self) -> std::sync::Arc<crate::gpu_view::GpuView> {
        if self.view.is_none() {
            self.view = Some(std::sync::Arc::new(crate::gpu_view::GpuView::new(self.instance.clone(), self.adapter.clone(), self.device.clone(), self.queue.clone(), self.fixed.clone())));
        }
        self.view.clone().unwrap()
    }

    /// Image courante de l'affichage à refaire (le processeur en a écrit une autre).
    pub fn forget_shown(&mut self) {
        self.shown_key = None;
    }

    /// Comme `present`, mais l'image va dans celle de l'affichage, sans relecture ; rend sa taille.
    pub fn present_view(&mut self, origin: u32, bpp: u32, fb_w: u32, w: u32, h: u32) -> Option<(u32, u32)> {
        let r = self.present_view_inner(origin, bpp, fb_w, w, h);
        self.kick();
        r
    }
    fn present_view_inner(&mut self, origin: u32, bpp: u32, fb_w: u32, w: u32, h: u32) -> Option<(u32, u32)> {
        self.hold = self.tq.is_none();
        self.flush();
        self.hold = false;
        let t0 = std::time::Instant::now();
        let view = self.view.clone()?;
        let addr = *self.images.iter().filter(|(a, i)| i.bpp == bpp && i.width == fb_w && origin >= **a && origin < **a + i.width * ROWS * i.bpp).max_by_key(|(a, _)| **a)?.0;
        // Rasteriseur matériel : texture de couleur plus récente lue directement (profondeur : repliée).
        let mut src = self.hw_source(addr);
        if src.as_ref().is_some_and(|s| s.0) {
            self.hw_pack_submit(&[addr]);
            src = None;
        }
        let img = &self.images[&addr];
        let k = self.k;
        let (ow, oh) = (w * k, h * k);
        let key = (addr, img.version, origin, w, h, k);
        if self.shown_key == Some(key) {
            return Some((ow, oh));
        }
        self.shown_key = Some(key);
        let off_px = (origin - addr) / bpp;
        let (row, colm) = (off_px / img.width, off_px % img.width);
        let n = (ow * oh) as u64;
        let (gx, gy, line) = Self::groups(n as u32);
        let params = self.params([img.off, img.width * k, (bpp == 4) as u32, NONE, k, img.width, ROWS, 0, ow, oh, row, colm, line, 0, 0, 0]);
        let iob = view.target(ow, oh);
        let empty = self.buf(&[], wgpu::BufferUsages::STORAGE);
        let bg = self.bind([&empty, &empty, &empty, &empty, &empty], &params, &iob);
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&self.cpd());
            match &src {
                Some((_, bg1)) => {
                    pass.set_pipeline(&self.hw.as_ref().unwrap().present_tex);
                    pass.set_bind_group(1, bg1, &[]);
                }
                None => pass.set_pipeline(&self.present),
            }
            pass.set_bind_group(0, &bg, &[0]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        self.tq_end(&mut enc);
        view.submitted(self.submit(enc.finish()));
        self.tq_collect(3);
        self.prof[3] += t0.elapsed();
        self.prof_n[3] += 1;
        Some((ow, oh))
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
        let addr = *self.images.iter().filter(|(a, i)| i.bpp == bpp && i.width == fb_w && origin >= **a && origin < **a + i.width * ROWS * i.bpp).max_by_key(|(a, _)| **a)?.0;
        self.hw_pack_submit(&[addr]);
        let img = &self.images[&addr];
        // Même image, pas redessinée : la dernière copie sert (Zelda calcule une image toutes les deux ou
        // trois trames du VI ; la relire à chaque trame coûtait autant que de la dessiner).
        let key = (addr, img.version, origin, w, h, self.k);
        if self.shown_key == Some(key) {
            if let Some((buf, pidx, pw, ph)) = self.shown.take() {
                let _ = self.device.poll(wgpu::PollType::Wait { submission_index: pidx, timeout: None });
                if let Ok(v) = buf.slice(..).get_mapped_range() {
                    self.last_frame = Some((bytemuck::cast_slice::<u8, u32>(&v).to_vec(), pw, ph));
                }
                buf.unmap();
            }
            if let Some(f) = &self.last_frame {
                return Some(f.clone());
            }
        }
        self.shown_key = Some(key);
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
            pass.set_bind_group(0, &bg, &[0]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        // Sans attendre : l'image de la trame précédente (prête, en général) est rendue, celle-ci le sera à
        // la suivante (une trame de décalage ; le processeur graphique dessine pendant que la console
        // continue).
        let mut enc = enc;
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: n * 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        enc.copy_buffer_to_buffer(&iob, 0, &dst, 0, n * 4);
        let idx = self.submit(enc.finish());
        dst.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let prev = self.shown.replace((dst, idx, ow, oh));
        let Some((buf, pidx, pw, ph)) = prev else {
            return self.last_frame.clone();
        };
        let t0 = std::time::Instant::now();
        let _ = self.device.poll(wgpu::PollType::Wait { submission_index: pidx, timeout: None });
        self.t_wait.set(self.t_wait.get() + t0.elapsed());
        let t1 = std::time::Instant::now();
        let out = match buf.slice(..).get_mapped_range() {
            Ok(v) => bytemuck::cast_slice::<u8, u32>(&v).to_vec(),
            Err(_) => return None,
        };
        buf.unmap();
        self.t_copy.set(self.t_copy.get() + t1.elapsed());
        self.last_frame = Some((out.clone(), pw, ph));
        Some((out, pw, ph))
    }
}

/// Étendue en x (pixels natifs) d'un triangle (mots de la primitive) sur les lignes [y0, y1] : min et
/// max de ses bords aux extrémités de chaque morceau (bords linéaires : extrêmes aux extrémités), ou None
/// s'il n'a aucune ligne là. Prudente : le nuanceur ne garde que les pixels entre les bords.
fn tri_rows(w: &[u32], y0: f32, y1: f32) -> Option<(f32, f32)> {
    let f = |i: usize| f32::from_bits(w[i]);
    let (yh, ym, yl, y_top) = (f(4), f(5), f(6), f(7));
    let (xh, dxhdy, xm, dxmdy, xl, dxldy) = (f(8), f(9), f(10), f(11), f(12), f(13));
    let ya = y0.max(yh) - 0.5;
    let yb = y1.min(yl) + 0.5;
    if y1 < yh || y0 >= yl {
        return None;
    }
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    let mut at = |x: f32| {
        lo = lo.min(x);
        hi = hi.max(x);
    };
    for y in [ya, yb] {
        at(xh + dxhdy * (y - y_top));
    }
    // Bord court du haut sur [ya, min(yb, ym)], du bas sur [max(ya, ym), yb] (les deux à ym).
    if ya < ym {
        at(xm + dxmdy * (ya - y_top));
        at(xm + dxmdy * (yb.min(ym) - y_top));
    }
    if yb >= ym {
        at(xl + dxldy * (ya.max(ym) - ym));
        at(xl + dxldy * (yb - ym));
    }
    if !(lo.is_finite() && hi.is_finite()) {
        return Some((f32::MIN, f32::MAX));
    }
    Some((lo, hi))
}

const SETTINGS: [&str; 22] = ["CC0", "CC1", "CC2", "CC3", "CC4", "CC5", "CC6", "CC7", "CC8", "CC9", "CC10", "CC11", "CC12", "CC13", "CC14", "CC15", "MLO", "MHI", "KIND0", "KIND1", "PKIND", "PFLAGS"];

/// Programme réduit à ces réglages (`wgsl_spec`) : bien plus vite préparé par le pilote que le programme entier
/// avec ses réglages en constantes. None : réduction impossible (ou N64_SPEC=0), le programme entier sert.
fn reduced(device: &wgpu::Device, hw: bool, key: &[u32], hwd: bool) -> Option<wgpu::ShaderModule> {
    use crate::wgsl_spec::{Source, Val};
    static SRC: [std::sync::OnceLock<Option<Source>>; 2] = [const { std::sync::OnceLock::new() }; 2];
    let src = SRC[hw as usize].get_or_init(|| {
        if std::env::var("N64_SPEC").as_deref() == Ok("0") {
            return None;
        }
        let text = if hw { hw_source() } else { include_str!("rdp_gpu.wgsl").to_string() };
        Source::parse(&text).map_err(|e| eprintln!("[n64] programme de dessin : {e}")).ok()
    });
    let mut set: Vec<(&str, Val)> = SETTINGS.iter().zip(key).map(|(n, v)| (*n, Val::U(*v))).collect();
    set.push(("HW", Val::B(hw)));
    set.push(("HWD", Val::B(hwd)));
    let text = src.as_ref()?.reduce(&set, if hw { &["vs_prim", "fs_prim"] } else { &["raster"] }).map_err(|e| eprintln!("[n64] programme de dessin : {e}")).ok()?;
    Some(crate::gpu_cache::module(&device, wgpu::ShaderModuleDescriptor { label: Some("rdp réduit"), source: wgpu::ShaderSource::Wgsl(text.into()) }))
}

fn hw_source() -> String {
    format!("enable dual_source_blending;\nenable clip_distances;\n{}\n{}", include_str!("rdp_gpu.wgsl"), include_str!("rdp_gpu_hw.wgsl"))
}

/// Programme de dessin pour ces réglages (constantes du programme spécialisé).
fn make_variant(device: &wgpu::Device, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>, key: &[u32; 22]) -> wgpu::ComputePipeline {
    let small = reduced(device, false, key, false);
    let consts: Vec<(&str, f64)> = if small.is_some() { Vec::new() } else { SETTINGS.iter().zip(key.iter()).map(|(n, v)| (*n, *v as f64)).collect() };
    let module = small.as_ref().unwrap_or(module);
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("raster"),
        layout: Some(layout),
        module,
        entry_point: Some("raster"),
        compilation_options: wgpu::PipelineCompilationOptions { constants: &consts, ..Default::default() },
        cache,
    })
}


fn hw_texture(device: &wgpu::Device, format: wgpu::TextureFormat, w: u32, h: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("rdp matériel"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default())
}

impl Hw {
    fn new(device: &wgpu::Device, compute_layout: &wgpu::BindGroupLayout, fixed: &crate::gpu_cache::Shared, dir: Option<&std::path::Path>) -> Hw {
        let cache = crate::gpu_cache::of(fixed);
        let src = hw_source();
        let module = crate::gpu_cache::module(&device, wgpu::ShaderModuleDescriptor { label: Some("rdp matériel"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let buf = |binding: u32, visibility: wgpu::ShaderStages, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: binding == 6, min_binding_size: if binding == 6 { wgpu::BufferSize::new(64) } else { None } },
            count: None,
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rdp matériel"),
            entries: &[buf(0, vf, ro), buf(1, vf, ro), buf(2, vf, ro), buf(4, wgpu::ShaderStages::FRAGMENT, rw), buf(6, vf, wgpu::BufferBindingType::Uniform), buf(7, wgpu::ShaderStages::FRAGMENT, rw), buf(8, wgpu::ShaderStages::FRAGMENT, ro)],
        });
        let tex = |binding: u32, sample_type: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rdp repli"),
            entries: &[tex(0, wgpu::TextureSampleType::Float { filterable: false }), tex(1, wgpu::TextureSampleType::Depth)],
        });
        let rpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("rdp matériel"), bind_group_layouts: &[Some(&layout)], ..Default::default() });
        let ppl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("rdp repli"), bind_group_layouts: &[Some(compute_layout), Some(&tex_layout)], ..Default::default() });
        let cpipe = |name: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&ppl), module: &module, entry_point: Some(name), compilation_options: Default::default(), cache });
        let (pack, resolve_tex, present_tex) = (cpipe("pack"), cpipe("resolve_tex"), cpipe("present_tex"));
        // (profondeur jointe, programme, couleur écrite, profondeur écrite)
        let unpack_pipe = |z: bool, entry: &str, color: bool, depth: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("dépliage"),
                layout: Some(&rpl),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: HW_COLOR, blend: None, write_mask: if color { wgpu::ColorWrites::ALL } else { wgpu::ColorWrites::empty() } })],
                }),
                primitive: Default::default(),
                depth_stencil: z.then(|| wgpu::DepthStencilState { format: HW_DEPTH, depth_write_enabled: Some(depth), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() }),
                multisample: Default::default(),
                multiview_mask: None,
                cache,
            })
        };
        let unpack = unpack_pipe(false, "fs_unpack", true, false);
        let unpack_cz = unpack_pipe(true, "fs_unpack_z", true, true);
        let unpack_c = unpack_pipe(true, "fs_unpack", true, false);
        let unpack_d = unpack_pipe(true, "fs_unpack_d", false, true);
        let dummy = (hw_texture(device, HW_COLOR, 1, 1), hw_texture(device, HW_DEPTH, 1, 1));
        let unpack_dz = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("dépliage de la profondeur"),
            layout: Some(&rpl),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_unpack_dz"), compilation_options: Default::default(), targets: &[] }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: HW_DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            multiview_mask: None,
            cache,
        });
        let simple = |entry: &str, color: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&rpl),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: if color { &[Some(wgpu::ColorTargetState { format: HW_COLOR, blend: None, write_mask: wgpu::ColorWrites::ALL })] } else { &[] },
                }),
                primitive: Default::default(),
                depth_stencil: (!color).then(|| wgpu::DepthStencilState { format: HW_DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() }),
                multisample: Default::default(),
                multiview_mask: None,
                cache,
            })
        };
        let (upload_c, upload_z) = (simple("fs_upload", true), simple("fs_upload_z", false));
        let fill_z = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("remplissage de la profondeur"),
            layout: Some(&rpl),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_prim"), compilation_options: wgpu::PipelineCompilationOptions { constants: &[("HW", 1.0)], ..Default::default() }, buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_fill_z"), compilation_options: wgpu::PipelineCompilationOptions { constants: &[("HW", 1.0)], ..Default::default() }, targets: &[] }),
            primitive: wgpu::PrimitiveState { front_face: wgpu::FrontFace::Cw, cull_mode: Some(wgpu::Face::Back), unclipped_depth: true, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: HW_DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            multiview_mask: None,
            cache,
        });
        let keys_path = dir.map(|d| d.join("programmes-rdp-materiel.bin"));
        Hw { module, layout, tex_layout, rpl, pack, resolve_tex, present_tex, unpack, unpack_cz, unpack_c, unpack_d, fill_z, unpack_dz, upload_c, upload_z, known: read_keys(keys_path.as_deref()), keys_path, asked: false, prebuilt: Default::default(), variants: HashMap::new(), imgs: HashMap::new(), dummy, bg: None }
    }
}

/// Programme du dessin matériel pour ces réglages (dernier mot : avec profondeur).
fn make_hw(device: &wgpu::Device, module: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, cache: Option<&wgpu::PipelineCache>, key: &[u32; 23]) -> wgpu::RenderPipeline {
        let z = key[22] != 0;
        let mut consts: Vec<(&str, f64)> = SETTINGS.iter().zip(key.iter()).map(|(n, v)| (*n, *v as f64)).collect();
        consts.push(("HW", 1.0));
        let mlo = key[16];
        let discard = mlo & 1 != 0 || (mlo & (1 << 13) != 0 && mlo & (1 << 14) == 0);
        consts.push(("HWD", discard as u32 as f64));
        let small = reduced(device, true, key, discard);
        if small.is_some() {
            consts.clear();
        }
        let module = small.as_ref().unwrap_or(module);
        let (compare, update) = (mlo & (1 << 4) != 0, mlo & (1 << 5) != 0);
        let opts = wgpu::PipelineCompilationOptions { constants: &consts, ..Default::default() };
        // Mélange : couleur × poids + image × (1 − poids) (poids : alpha de la seconde sortie) ; alpha écrit.
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Src1Alpha, dst_factor: wgpu::BlendFactor::OneMinusSrc1Alpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add },
        };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("dessin matériel"),
            layout: Some(layout),
            vertex: wgpu::VertexState { module, entry_point: Some("vs_prim"), compilation_options: opts.clone(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_prim"),
                compilation_options: opts,
                targets: &[Some(wgpu::ColorTargetState { format: HW_COLOR, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { front_face: wgpu::FrontFace::Cw, cull_mode: Some(wgpu::Face::Back), unclipped_depth: true, ..Default::default() },
            depth_stencil: z.then(|| wgpu::DepthStencilState {
                format: HW_DEPTH,
                depth_write_enabled: Some(update),
                depth_compare: Some(if compare { wgpu::CompareFunction::LessEqual } else { wgpu::CompareFunction::Always }),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache,
        })
}

/// Réglages d'une liste gardée (mots de 32 bits, `N` par réglage).
fn read_keys<const N: usize>(p: Option<&std::path::Path>) -> Vec<[u32; N]> {
    let Some(b) = p.and_then(|p| std::fs::read(p).ok()) else { return Vec::new() };
    let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    w.chunks_exact(N).map(|c| c.try_into().unwrap()).collect()
}
fn key_bytes<'a, const N: usize>(keys: impl Iterator<Item = &'a [u32; N]>) -> Vec<u8> {
    let mut k: Vec<[u32; N]> = keys.copied().collect();
    k.sort_unstable();
    k.dedup();
    k.iter().flatten().flat_map(|v| v.to_le_bytes()).collect()
}

/// Crée les programmes `keys` par des fils à part, rangés dans `out` au fur et à mesure.
fn prebuild<K: Copy + Eq + std::hash::Hash + Send + Sync + 'static, P: Send + 'static>(keys: Vec<K>, out: std::sync::Arc<std::sync::Mutex<HashMap<K, P>>>, make: impl Fn(&K) -> P + Send + Sync + 'static) {
    if keys.is_empty() {
        return;
    }
    let job = std::sync::Arc::new((keys, std::sync::atomic::AtomicUsize::new(0), make));
    let n = std::thread::available_parallelism().map_or(2, |n| n.get() / 3).clamp(1, 4);
    for _ in 0..n {
        let (job, out) = (job.clone(), out.clone());
        let _ = std::thread::Builder::new().name("programmes rdp".into()).spawn(move || {
            while let Some(k) = job.0.get(job.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                let p = (job.2)(k);
                out.lock().unwrap().insert(*k, p);
            }
        });
    }
}

/// Programmes de `keys` mis dans `have` : pris dans ceux faits d'avance, sinon créés ici, tous à la fois par
/// plusieurs fils. Vrai s'il a fallu en créer.
fn gather<K: Copy + Eq + std::hash::Hash + Send + Sync, P: Send>(have: &mut HashMap<K, P>, ready: &std::sync::Mutex<HashMap<K, P>>, keys: &[K], make: &(dyn Fn(&K) -> P + Sync)) -> bool {
    let mut miss: Vec<K> = Vec::new();
    for k in keys {
        if have.contains_key(k) || miss.contains(k) {
            continue;
        }
        match ready.lock().unwrap().remove(k) {
            Some(p) => drop(have.insert(*k, p)),
            None => miss.push(*k),
        }
    }
    let made: Vec<std::sync::Mutex<Option<P>>> = miss.iter().map(|_| std::sync::Mutex::new(None)).collect();
    crate::pool::run(miss.len(), &|i| *made[i].lock().unwrap() = Some(make(&miss[i])));
    for (k, p) in miss.iter().zip(made) {
        have.insert(*k, p.into_inner().unwrap().expect("programme créé"));
    }
    !miss.is_empty()
}

#[cfg(test)]
mod tests {
    use crate::wgsl_spec::{Source, Val};

    /// Les deux programmes de dessin, réduits à des réglages au hasard, sont acceptés par naga.
    #[test]
    fn programmes_reduits() {
        let mut x = 0x1234_5678u32;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for (hw, text) in [(false, include_str!("rdp_gpu.wgsl").to_string()), (true, super::hw_source())] {
            let src = Source::parse(&text).unwrap();
            for n in 0..300 {
                let mut set: Vec<(&str, Val)> = super::SETTINGS.iter().map(|s| (*s, Val::U(rnd()))).collect();
                for s in &mut set[..16] {
                    s.1 = Val::U(rnd() % 32);
                }
                for (i, m) in [(18, 8), (19, 8), (20, 4), (21, 256)] {
                    set[i].1 = Val::U(rnd() % m);
                }
                set.push(("HW", Val::B(hw)));
                set.push(("HWD", Val::B(n % 2 == 1)));
                let t = src.reduce(&set, if hw { &["vs_prim", "fs_prim"] } else { &["raster"] }).unwrap();
                assert!(t.len() < text.len());
                let m = wgpu::naga::front::wgsl::parse_str(&t).unwrap_or_else(|e| panic!("{}\n{t}", e.emit_to_string(&t)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{e:?}\n{t}"));
            }
        }
    }
}
