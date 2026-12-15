//! Pilote Vulkan fourni (Turnip, pilote libre de Mesa pour les GPU Adreno) chargé directement, sans le
//! chargeur Vulkan d'Android : point d'entrée pris dans le module HAL « HMI » (format des pilotes Turnip
//! pour Android) ou, à défaut, l'entrée d'ICD. Comme dans romcloud-native (runtime/rcn_vulkan.c).
//!
//! Seul, sans le chargeur, pas de surface Android (dessin hors écran : essais en ligne de commande) ; avec
//! libadrenotools (RCE_ADRENOTOOLS_DIR), le chargeur d'Android avec le pilote glissé dessous.

/// Instance wgpu sur le pilote `path` (fichier .so) ; Err avec la raison sinon.
#[cfg(target_os = "android")]
pub fn instance(path: &str) -> Result<wgpu::Instance, String> {
    use ash::vk;
    use std::ffi::{c_char, c_void, CStr, CString};

    // hardware/hardware.h et hardware/hwvulkan.h (64 bits) : seuls les champs lus sont nommés.
    #[repr(C)]
    struct HwModule {
        tag: u32,
        versions: u32,
        id: *const c_char,
        name: *const c_char,
        author: *const c_char,
        methods: *const HwMethods,
    }
    #[repr(C)]
    struct HwMethods {
        open: unsafe extern "C" fn(*const HwModule, *const c_char, *mut *mut HwVulkanDevice) -> i32,
    }
    #[repr(C)]
    struct HwVulkanDevice {
        tag: u32,
        version: u32,
        module: *const HwModule,
        reserved: [u64; 12],
        close: *const c_void,
        enumerate_instance_extension_properties: *const c_void,
        create_instance: *const c_void,
        get_instance_proc_addr: *const c_void,
    }

    fn dl_error() -> String {
        // SAFETY : dlerror rend une chaîne C valable jusqu'au prochain appel, ou NULL.
        unsafe {
            let e = libc::dlerror();
            if e.is_null() { "dlopen".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() }
        }
    }

    // SAFETY : bibliothèque d'un pilote Vulkan ; structures du format HAL d'Android ; instance créée
    // avec les extensions données ensuite à wgpu-hal (contrat de `from_raw`).
    unsafe {
        let mut gipa: *const c_void = std::ptr::null();
        // Par libadrenotools (dossier de libadrenotools.so et de ses relais : RCE_ADRENOTOOLS_DIR) : le
        // chargeur Vulkan d'Android ouvert avec le pilote glissé dessous, surfaces Android comprises.
        // Une seule fois par processus (espace de noms et relais installés pour de bon) : le chargeur
        // ouvert est gardé, pour ce pilote seulement.
        static OPENED: std::sync::Mutex<Option<(String, usize)>> = std::sync::Mutex::new(None);
        let mut opened = OPENED.lock().unwrap();
        if let Some((p, g)) = opened.as_ref() {
            if p != path {
                return Err("autre pilote déjà chargé : relancer l'application".into());
            }
            gipa = *g as *const c_void;
        } else if let Some(dir) = std::env::var("RCE_ADRENOTOOLS_DIR").ok().filter(|d| !d.is_empty()) {
            let dir = if dir.ends_with('/') { dir } else { format!("{dir}/") };
            let lib = libc::dlopen(CString::new(format!("{dir}libadrenotools.so")).unwrap().as_ptr(), libc::RTLD_NOW);
            if lib.is_null() {
                return Err(format!("libadrenotools : {}", dl_error()));
            }
            let open = libc::dlsym(lib, c"adrenotools_open_libvulkan".as_ptr());
            if open.is_null() {
                return Err("adrenotools_open_libvulkan absent".into());
            }
            type Open = unsafe extern "C" fn(i32, i32, *const c_char, *const c_char, *const c_char, *const c_char, *const c_char, *mut *mut c_void) -> *mut c_void;
            let open: Open = std::mem::transmute(open);
            let (ddir, name) = match path.rfind('/') {
                Some(i) => (&path[..=i], &path[i + 1..]),
                None => return Err("chemin du pilote sans dossier".into()),
            };
            let (hook, ddir, name) = (CString::new(dir).unwrap(), CString::new(ddir).unwrap(), CString::new(name).unwrap());
            // ADRENOTOOLS_DRIVER_CUSTOM = 1.
            let loader = open(libc::RTLD_NOW, 1, std::ptr::null(), hook.as_ptr(), ddir.as_ptr(), name.as_ptr(), std::ptr::null(), std::ptr::null_mut());
            if loader.is_null() {
                return Err(format!("adrenotools_open_libvulkan : {}", dl_error()));
            }
            gipa = libc::dlsym(loader, c"vkGetInstanceProcAddr".as_ptr());
            if !gipa.is_null() {
                *opened = Some((path.to_string(), gipa as usize));
            }
        }
        drop(opened);
        let c = CString::new(path).map_err(|e| e.to_string())?;
        let lib = if gipa.is_null() { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) } else { std::ptr::null_mut() };
        if gipa.is_null() && lib.is_null() {
            return Err(dl_error());
        }
        let hmi = if gipa.is_null() { libc::dlsym(lib, c"HMI".as_ptr()) as *const HwModule } else { std::ptr::null() };
        if !hmi.is_null() && !(*hmi).methods.is_null() {
            let mut dev: *mut HwVulkanDevice = std::ptr::null_mut();
            if ((*(*hmi).methods).open)(hmi, c"vk0".as_ptr(), &mut dev) == 0 && !dev.is_null() {
                gipa = (*dev).get_instance_proc_addr;
            }
        }
        if gipa.is_null() {
            let neg = libc::dlsym(lib, c"vk_icdNegotiateLoaderICDInterfaceVersion".as_ptr());
            if !neg.is_null() {
                let neg: unsafe extern "C" fn(*mut u32) -> vk::Result = std::mem::transmute(neg);
                let mut v = 5u32;
                let _ = neg(&mut v);
            }
            gipa = libc::dlsym(lib, c"vk_icdGetInstanceProcAddr".as_ptr());
        }
        if gipa.is_null() {
            return Err("pas de point d'entrée Vulkan (HMI, vk_icdGetInstanceProcAddr)".into());
        }
        let real: vk::PFN_vkGetInstanceProcAddr = std::mem::transmute::<*const c_void, vk::PFN_vkGetInstanceProcAddr>(gipa);
        // Couche contre l'attente sans fin de KGSL (voir `kgsl`), sauf RCE_KGSL_SHIM=0.
        let gipa = if std::env::var("RCE_KGSL_SHIM").as_deref() == Ok("0") { real } else { kgsl::install(real) };
        let entry = ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: gipa });
        let ver = entry.try_enumerate_instance_version().ok().flatten().unwrap_or(vk::API_VERSION_1_0);
        let flags = wgpu::InstanceFlags::empty();
        let exts = wgpu::hal::vulkan::Instance::desired_extensions(&entry, ver, flags).map_err(|e| e.to_string())?;
        let names: Vec<*const c_char> = exts.iter().map(|e| e.as_ptr()).collect();
        let app = vk::ApplicationInfo::default()
            .application_name(c"romcloud-emu")
            .engine_name(c"wgpu-hal")
            .engine_version(2)
            .api_version(if ver < vk::API_VERSION_1_1 { vk::API_VERSION_1_0 } else { vk::API_VERSION_1_3 });
        let ci = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&names);
        let raw = entry.create_instance(&ci, None).map_err(|e| format!("vkCreateInstance : {e}"))?;
        let mut sdk = [0 as c_char; 92];
        libc::__system_property_get(c"ro.build.version.sdk".as_ptr(), sdk.as_mut_ptr());
        let sdk = CStr::from_ptr(sdk.as_ptr()).to_str().ok().and_then(|s| s.parse().ok()).unwrap_or(30);
        let hal = wgpu::hal::vulkan::Instance::from_raw(entry, raw, ver, sdk, None, exts, flags, Default::default(), false, Default::default(), None, None).map_err(|e| e.to_string())?;
        Ok(wgpu::Instance::from_hal::<wgpu::hal::api::Vulkan>(hal))
    }
}

/// Turnip sur KGSL (noyau des Adreno sous Android) : une question « fini ? » (délai nul :
/// vkGetFenceStatus, vkGetSemaphoreCounterValue, attente à 0) devient l'appel
/// IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID avec timeout = 0, que le noyau prend pour une attente SANS FIN
/// (adreno_drawctxt_wait : « If timeout is 0, wait forever »). wgpu en pose une à chaque envoi : le
/// processeur attendait la fin du travail du processeur graphique à chaque fois.
///
/// Couche entre wgpu et le pilote : sémaphores « timeline » cachés (wgpu prend des fences ; leur émulation
/// par Mesa interroge aussi à délai nul pendant les envois), fence de chaque envoi attendue sans fin
/// (ce qui marche) par un fil à part, et questions sur ces fences répondues d'après lui.
///
/// Elle retire aussi le sémaphore « relais » que wgpu passe d'un envoi au suivant : Mesa en fait un fichier
/// de synchronisation que le noyau attend avant de lancer l'envoi suivant, d'où un trou entre deux envois.
/// Une seule file ici : l'ordre des envois et les barrières posées par wgpu suffisent. Les sémaphores de
/// l'écran restent. RCE_KGSL_RELAY=1 garde le relais (comparaison).
#[cfg(target_os = "android")]
mod kgsl {
    use ash::vk;
    use ash::vk::Handle;
    use std::collections::{HashMap, HashSet};
    use std::ffi::{c_char, CStr};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
    use std::sync::{mpsc, Condvar, Mutex, OnceLock};

    static GIPA: AtomicUsize = AtomicUsize::new(0);
    static GDPA: AtomicUsize = AtomicUsize::new(0);
    static FEAT2: AtomicUsize = AtomicUsize::new(0);
    static FEAT2_KHR: AtomicUsize = AtomicUsize::new(0);
    static SUBMIT: AtomicUsize = AtomicUsize::new(0);
    static STATUS: AtomicUsize = AtomicUsize::new(0);
    static WAIT: AtomicUsize = AtomicUsize::new(0);
    static RESET: AtomicUsize = AtomicUsize::new(0);
    static DESTROY: AtomicUsize = AtomicUsize::new(0);
    static CREATE: AtomicUsize = AtomicUsize::new(0);
    static DESTROY_SEM: AtomicUsize = AtomicUsize::new(0);
    /// Appareil (un seul ici), vu à la création des fences.
    static DEVICE: AtomicU64 = AtomicU64::new(0);

    /// Fences suivies : numéro d'envoi de chacune (finies dans l'ordre : une seule file).
    struct State {
        seq: u64,
        fences: Option<HashMap<u64, u64>>,
    }
    static STATE: Mutex<State> = Mutex::new(State { seq: 0, fences: None });
    /// Sémaphores relais dont le signal a été retiré : l'attente qui va avec l'est aussi.
    static RELAYS: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
    static KEEP_RELAY: OnceLock<bool> = OnceLock::new();
    /// Dernier envoi fini (vu par le fil d'attente).
    static DONE: Mutex<u64> = Mutex::new(0);
    static DONE_CV: Condvar = Condvar::new();
    type Job = (u64, u64, u64, std::time::Instant);
    /// Temps d'occupation du processeur graphique (ns) et nombre d'envois finis.
    pub static BUSY: AtomicU64 = AtomicU64::new(0);
    pub static SUBMITS: AtomicU64 = AtomicU64::new(0);
    static WAITER: OnceLock<Mutex<mpsc::Sender<Job>>> = OnceLock::new();

    pub fn install(real: vk::PFN_vkGetInstanceProcAddr) -> vk::PFN_vkGetInstanceProcAddr {
        GIPA.store(real as *const () as usize, Relaxed);
        gipa
    }

    type Void = vk::PFN_vkVoidFunction;

    unsafe fn real<T: Copy>(slot: &AtomicUsize) -> T {
        let v = slot.load(Relaxed);
        assert!(v != 0, "fonction Vulkan absente");
        std::mem::transmute_copy(&v)
    }

    /// Fonctions suivies : garde celle du pilote (`got`) et rend la nôtre.
    unsafe fn hook(name: &CStr, got: Void) -> Void {
        let Some(f) = got else { return None };
        let (slot, ours): (&AtomicUsize, usize) = match name.to_bytes() {
            b"vkGetDeviceProcAddr" => (&GDPA, gdpa as *const () as usize),
            b"vkGetPhysicalDeviceFeatures2" => (&FEAT2, features2 as *const () as usize),
            b"vkGetPhysicalDeviceFeatures2KHR" => (&FEAT2_KHR, features2_khr as *const () as usize),
            b"vkQueueSubmit" => (&SUBMIT, queue_submit as *const () as usize),
            b"vkGetFenceStatus" => (&STATUS, fence_status as *const () as usize),
            b"vkWaitForFences" => (&WAIT, wait_fences as *const () as usize),
            b"vkResetFences" => (&RESET, reset_fences as *const () as usize),
            b"vkDestroyFence" => (&DESTROY, destroy_fence as *const () as usize),
            b"vkDestroySemaphore" => (&DESTROY_SEM, destroy_semaphore as *const () as usize),
            b"vkCreateFence" => (&CREATE, create_fence as *const () as usize),
            _ => return got,
        };
        slot.store(f as *const () as usize, Relaxed);
        std::mem::transmute::<usize, Void>(ours)
    }

    unsafe extern "system" fn gipa(instance: vk::Instance, name: *const c_char) -> Void {
        let r: vk::PFN_vkGetInstanceProcAddr = real(&GIPA);
        hook(CStr::from_ptr(name), r(instance, name))
    }

    unsafe extern "system" fn gdpa(device: vk::Device, name: *const c_char) -> Void {
        let r: vk::PFN_vkGetDeviceProcAddr = real(&GDPA);
        hook(CStr::from_ptr(name), r(device, name))
    }

    unsafe fn hide_timeline(f: *mut vk::PhysicalDeviceFeatures2) {
        let mut p = (*f).p_next as *mut vk::BaseOutStructure;
        while !p.is_null() {
            match (*p).s_type {
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => (*(p as *mut vk::PhysicalDeviceVulkan12Features)).timeline_semaphore = vk::FALSE,
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES => (*(p as *mut vk::PhysicalDeviceTimelineSemaphoreFeatures)).timeline_semaphore = vk::FALSE,
                _ => {}
            }
            p = (*p).p_next;
        }
    }

    unsafe extern "system" fn features2(pd: vk::PhysicalDevice, f: *mut vk::PhysicalDeviceFeatures2) {
        let r: vk::PFN_vkGetPhysicalDeviceFeatures2 = real(&FEAT2);
        r(pd, f);
        hide_timeline(f);
    }

    unsafe extern "system" fn features2_khr(pd: vk::PhysicalDevice, f: *mut vk::PhysicalDeviceFeatures2) {
        let r: vk::PFN_vkGetPhysicalDeviceFeatures2 = real(&FEAT2_KHR);
        r(pd, f);
        hide_timeline(f);
    }

    /// Fil qui attend sans fin chaque fence envoyée, dans l'ordre (délai « infini » : -1 pour KGSL, correct).
    fn waiter() -> &'static Mutex<mpsc::Sender<Job>> {
        WAITER.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<Job>();
            std::thread::Builder::new()
                .name("kgsl fences".into())
                .spawn(move || {
                    let mut last = std::time::Instant::now();
                    for (dev, f, seq, sent) in rx {
                        // SAFETY : fence vivante (wgpu ne la remet à zéro ni ne la détruit avant de la savoir
                        // finie, ce que seul ce fil annonce).
                        unsafe {
                            let w: vk::PFN_vkWaitForFences = real(&WAIT);
                            let f = vk::Fence::from_raw(f);
                            let _ = w(vk::Device::from_raw(dev), 1, &f, vk::TRUE, u64::MAX);
                        }
                        // Occupé depuis l'envoi, ou depuis la fin du précédent s'il attendait son tour.
                        let end = std::time::Instant::now();
                        BUSY.fetch_add(end.saturating_duration_since(last.max(sent)).as_nanos() as u64, Relaxed);
                        SUBMITS.fetch_add(1, Relaxed);
                        last = end;
                        let mut d = DONE.lock().unwrap();
                        *d = (*d).max(seq);
                        DONE_CV.notify_all();
                    }
                })
                .expect("fil des fences");
            Mutex::new(tx)
        })
    }

    unsafe extern "system" fn create_fence(device: vk::Device, info: *const vk::FenceCreateInfo, alloc: *const vk::AllocationCallbacks, out: *mut vk::Fence) -> vk::Result {
        DEVICE.store(device.as_raw(), Relaxed);
        let r: vk::PFN_vkCreateFence = real(&CREATE);
        r(device, info, alloc, out)
    }

    unsafe extern "system" fn queue_submit(queue: vk::Queue, n: u32, infos: *const vk::SubmitInfo, fence: vk::Fence) -> vk::Result {
        let r: vk::PFN_vkQueueSubmit = real(&SUBMIT);
        let sent = std::time::Instant::now();
        let res = if n == 1 && !*KEEP_RELAY.get_or_init(|| std::env::var("RCE_KGSL_RELAY").as_deref() == Ok("1")) {
            let info = without_relay(*infos);
            r(queue, 1, &info, fence)
        } else {
            r(queue, n, infos, fence)
        };
        if res == vk::Result::SUCCESS && fence != vk::Fence::null() {
            let seq = {
                let mut st = STATE.lock().unwrap();
                st.seq += 1;
                let seq = st.seq;
                st.fences.get_or_insert_with(HashMap::new).insert(fence.as_raw(), seq);
                seq
            };
            let _ = waiter().lock().unwrap().send((DEVICE.load(Relaxed), fence.as_raw(), seq, sent));
        }
        res
    }

    /// Envoi sans le relais de wgpu-hal (`Queue::submit`) : toujours le dernier signal de la liste (pas de
    /// sémaphore « timeline » après lui, ils sont cachés) et la dernière attente de l'envoi suivant.
    unsafe fn without_relay<'a>(mut info: vk::SubmitInfo<'a>) -> vk::SubmitInfo<'a> {
        let mut g = RELAYS.lock().unwrap();
        let set = g.get_or_insert_with(HashSet::new);
        if info.wait_semaphore_count > 0 {
            let last = *info.p_wait_semaphores.add(info.wait_semaphore_count as usize - 1);
            if set.remove(&last.as_raw()) {
                info.wait_semaphore_count -= 1;
            }
        }
        if info.signal_semaphore_count > 0 {
            let last = *info.p_signal_semaphores.add(info.signal_semaphore_count as usize - 1);
            set.insert(last.as_raw());
            info.signal_semaphore_count -= 1;
        }
        info
    }

    unsafe extern "system" fn destroy_semaphore(device: vk::Device, sem: vk::Semaphore, alloc: *const vk::AllocationCallbacks) {
        if let Some(set) = RELAYS.lock().unwrap().as_mut() {
            set.remove(&sem.as_raw());
        }
        let r: vk::PFN_vkDestroySemaphore = real(&DESTROY_SEM);
        r(device, sem, alloc)
    }

    fn tracked(fence: vk::Fence) -> Option<u64> {
        STATE.lock().unwrap().fences.as_ref().and_then(|m| m.get(&fence.as_raw()).copied())
    }

    unsafe extern "system" fn fence_status(device: vk::Device, fence: vk::Fence) -> vk::Result {
        match tracked(fence) {
            Some(seq) => {
                if *DONE.lock().unwrap() >= seq {
                    vk::Result::SUCCESS
                } else {
                    vk::Result::NOT_READY
                }
            }
            None => {
                let r: vk::PFN_vkGetFenceStatus = real(&STATUS);
                r(device, fence)
            }
        }
    }

    unsafe extern "system" fn wait_fences(device: vk::Device, n: u32, fences: *const vk::Fence, all: vk::Bool32, timeout: u64) -> vk::Result {
        let list = std::slice::from_raw_parts(fences, n as usize);
        let seqs: Option<Vec<u64>> = list.iter().map(|&f| tracked(f)).collect();
        let Some(seqs) = seqs.filter(|v| !v.is_empty()) else {
            let r: vk::PFN_vkWaitForFences = real(&WAIT);
            return r(device, n, fences, all, timeout);
        };
        let target = if all != 0 { *seqs.iter().max().unwrap() } else { *seqs.iter().min().unwrap() };
        let deadline = std::time::Instant::now().checked_add(std::time::Duration::from_nanos(timeout));
        let mut d = DONE.lock().unwrap();
        while *d < target {
            match deadline {
                None => d = DONE_CV.wait(d).unwrap(),
                Some(t) => {
                    let now = std::time::Instant::now();
                    if now >= t {
                        return vk::Result::TIMEOUT;
                    }
                    d = DONE_CV.wait_timeout(d, t - now).unwrap().0;
                }
            }
        }
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn reset_fences(device: vk::Device, n: u32, fences: *const vk::Fence) -> vk::Result {
        if let Some(m) = STATE.lock().unwrap().fences.as_mut() {
            for f in std::slice::from_raw_parts(fences, n as usize) {
                m.remove(&f.as_raw());
            }
        }
        let r: vk::PFN_vkResetFences = real(&RESET);
        r(device, n, fences)
    }

    unsafe extern "system" fn destroy_fence(device: vk::Device, fence: vk::Fence, alloc: *const vk::AllocationCallbacks) {
        if let Some(m) = STATE.lock().unwrap().fences.as_mut() {
            m.remove(&fence.as_raw());
        }
        let r: vk::PFN_vkDestroyFence = real(&DESTROY);
        r(device, fence, alloc)
    }
}

/// Avec le pilote fourni : secondes d'occupation du processeur graphique et envois finis depuis le début.
pub fn gpu_time() -> Option<(f64, u64)> {
    #[cfg(target_os = "android")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        let n = kgsl::SUBMITS.load(Relaxed);
        (n > 0).then(|| (kgsl::BUSY.load(Relaxed) as f64 / 1e9, n))
    }
    #[cfg(not(target_os = "android"))]
    None
}

#[cfg(not(target_os = "android"))]
pub fn instance(_path: &str) -> Result<wgpu::Instance, String> {
    Err("pilote Vulkan fourni : Android seulement".into())
}
