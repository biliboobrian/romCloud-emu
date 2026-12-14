//! Interface avec l'application (classe com.romcloud.emu.Native). Écrite sans bibliothèque : les quelques
//! fonctions de la table JNI utilisées sont prises à leur position (fixe depuis Java 1.4).
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::Mutex;

use crate::system::{self, Machine};

type Env = *mut *const *const c_void;
type JObject = *mut c_void;

const NEW_STRING_UTF: usize = 167;
const GET_STRING_UTF_CHARS: usize = 169;
const RELEASE_STRING_UTF_CHARS: usize = 170;
const GET_DIRECT_BUFFER_ADDRESS: usize = 230;
const GET_DIRECT_BUFFER_CAPACITY: usize = 231;

unsafe fn table(env: Env, index: usize) -> *const c_void {
    *(*env).add(index)
}

unsafe fn string(env: Env, s: JObject) -> String {
    if s.is_null() {
        return String::new();
    }
    let get: unsafe extern "system" fn(Env, JObject, *mut u8) -> *const c_char = std::mem::transmute(table(env, GET_STRING_UTF_CHARS));
    let release: unsafe extern "system" fn(Env, JObject, *const c_char) = std::mem::transmute(table(env, RELEASE_STRING_UTF_CHARS));
    let p = get(env, s, std::ptr::null_mut());
    if p.is_null() {
        return String::new();
    }
    let out = CStr::from_ptr(p).to_string_lossy().into_owned();
    release(env, s, p);
    out
}

unsafe fn new_string(env: Env, s: &str) -> JObject {
    let new: unsafe extern "system" fn(Env, *const c_char) -> JObject = std::mem::transmute(table(env, NEW_STRING_UTF));
    let c = CString::new(s.replace('\0', " ")).unwrap_or_default();
    new(env, c.as_ptr())
}

unsafe fn buffer(env: Env, b: JObject) -> (*mut u8, usize) {
    if b.is_null() {
        return (std::ptr::null_mut(), 0);
    }
    let addr: unsafe extern "system" fn(Env, JObject) -> *mut c_void = std::mem::transmute(table(env, GET_DIRECT_BUFFER_ADDRESS));
    let cap: unsafe extern "system" fn(Env, JObject) -> i64 = std::mem::transmute(table(env, GET_DIRECT_BUFFER_CAPACITY));
    (addr(env, b) as *mut u8, cap(env, b).max(0) as usize)
}

static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

fn set_error(e: String) {
    *LAST_ERROR.lock().unwrap() = e;
}

struct Handle {
    machine: Box<dyn Machine>,
    audio: Vec<i16>,
    filter: crate::filter::Filter,
    scaled: Vec<u32>,
    tmp: Vec<u32>,
    /// La dernière image est dans `scaled` (filtre), sinon c'est celle de la machine.
    shown_scaled: bool,
}

unsafe fn handle<'a>(h: i64) -> Option<&'a mut Handle> {
    (h as *mut Handle).as_mut()
}

fn guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(p) => {
            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            set_error(format!("erreur interne : {msg}"));
            fallback
        }
    }
}

/// open(system, romPath, dir, recompile) : machine du jeu, ou 0 (voir lastError).
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_open(env: Env, _: JObject, system: JObject, rom: JObject, dir: JObject, recompile: u8) -> i64 {
    let (system, rom, dir) = (string(env, system), string(env, rom), string(env, dir));
    guard(0, || {
        let dir = if dir.is_empty() { None } else { Some(Path::new(&dir)) };
        match system::open_path(&system, Path::new(&rom), dir, recompile != 0) {
            Ok(machine) => Box::into_raw(Box::new(Handle { machine, audio: Vec::with_capacity(8192), filter: Default::default(), scaled: Vec::new(), tmp: Vec::new(), shown_scaled: false })) as i64,
            Err(e) => {
                set_error(e);
                0
            }
        }
    })
}

/// setBiosDir(dossier) : fichiers BIOS de l'utilisateur, à donner avant open.
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_setBiosDir(env: Env, _: JObject, dir: JObject) {
    let dir = string(env, dir);
    guard((), || system::set_bios_dir(Path::new(&dir)));
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_lastError(env: Env, _: JObject) -> JObject {
    let e = LAST_ERROR.lock().unwrap().clone();
    new_string(env, &e)
}

/// size(handle) : largeur << 16 | hauteur de l'image rendue (agrandie par le filtre).
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_size(_: Env, _: JObject, h: i64) -> i32 {
    handle(h).map(|h| {
        let i = h.machine.info();
        let f = h.filter.factor() as u32;
        (((i.width * f) << 16) | (i.height * f)) as i32
    }).unwrap_or(0)
}

/// setFilter(handle, filtre) : 0 aucun, 1 Scale2x, 2 Scale3x, 3 Scale4x.
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_setFilter(_: Env, _: JObject, h: i64, filter: i32) {
    if let Some(h) = handle(h) {
        h.filter = crate::filter::Filter::from_index(filter);
        h.machine.set_layer_capture(matches!(h.filter, crate::filter::Filter::XbrzLayers(_)));
    }
}

/// setInternalScale(handle, k) : résolution interne (images en 3D), 1 = celle de la console.
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_setInternalScale(_: Env, _: JObject, h: i64, k: i32) {
    if let Some(h) = handle(h) {
        h.machine.set_internal_scale(k.max(1) as u32);
    }
}

/// setSmooth2d(handle, mode) : lissage des images 2D (rectangles texturés) en résolution interne :
/// 0 aucun, 1 bilinéaire, 2 xBRZ.
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_setSmooth2d(_: Env, _: JObject, h: i64, mode: i32) {
    if let Some(h) = handle(h) {
        h.machine.set_smooth_2d(mode.clamp(0, 2) as u8);
    }
}

/// setTextureRelief(handle, on) : relief des textures (normales de Sobel, lumières du jeu).
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_setTextureRelief(_: Env, _: JObject, h: i64, on: bool) {
    if let Some(h) = handle(h) {
        h.machine.set_texture_relief(on);
    }
}

/// arcadeTitle(archive) : null si ce n'est pas un jeu d'arcade reconnu, sinon son titre ("" s'il est inconnu).
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_arcadeTitle(env: Env, _: JObject, path: JObject) -> JObject {
    let path = string(env, path);
    match guard(None, || {
        let small = std::fs::metadata(&path).is_ok_and(|m| m.len() < 200 << 20);
        crate::arcade::recognize(if small { std::fs::read(&path).ok()? } else { return None })
    }) {
        Some(t) => new_string(env, t.unwrap_or("")),
        None => std::ptr::null_mut(),
    }
}

/// detect(fichier) : système d'un disque d'après son contenu, ou null.
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_detect(env: Env, _: JObject, path: JObject) -> JObject {
    let path = string(env, path);
    match guard(None, || system::detect(Path::new(&path))) {
        Some(s) => new_string(env, s),
        None => std::ptr::null_mut(),
    }
}

/// Jeux en plusieurs disques : nombre, et changement de disque.
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_discCount(_: Env, _: JObject, h: i64) -> i32 {
    handle(h).map(|h| h.machine.disc_count() as i32).unwrap_or(1)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_setDisc(_: Env, _: JObject, h: i64, i: i32) {
    if let Some(h) = handle(h) {
        guard((), || h.machine.set_disc(i.max(0) as usize));
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_sampleRate(_: Env, _: JObject, h: i64) -> i32 {
    handle(h).map(|h| h.machine.info().sample_rate as i32).unwrap_or(48000)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_fpsMilli(_: Env, _: JObject, h: i64) -> i32 {
    handle(h).map(|h| (h.machine.info().fps * 1000.0) as i32).unwrap_or(60_000)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_precompile(_: Env, _: JObject, h: i64) -> i32 {
    match handle(h) {
        Some(h) => guard(-1, || h.machine.precompile() as i32),
        None => -1,
    }
}

/// runFrame(handle, buttons, frame) : une image, copiée dans `frame` (ByteBuffer direct, RGBA).
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_runFrame(env: Env, _: JObject, h: i64, buttons: i32, frame: JObject) -> u8 {
    let Some(h) = handle(h) else { return 0 };
    let (dst, cap) = buffer(env, frame);
    guard(0, || {
        h.machine.run_frame(buttons as u32);
        let info = h.machine.info();
        let layered = match h.filter {
            crate::filter::Filter::XbrzLayers(n) => h.machine.render_layers(n as usize, &mut h.scaled).is_some(),
            _ => false,
        };
        let px: &[u32] = if layered {
            &h.scaled
        } else if h.filter == crate::filter::Filter::None {
            h.machine.frame()
        } else {
            crate::filter::apply(h.filter, h.machine.frame(), info.width as usize, info.height as usize, &mut h.scaled, &mut h.tmp);
            &h.scaled
        };
        let bytes = (px.len() * 4).min(cap);
        if !dst.is_null() {
            std::ptr::copy_nonoverlapping(px.as_ptr() as *const u8, dst, bytes);
        }
        h.shown_scaled = layered || h.filter != crate::filter::Filter::None;
        h.machine.take_audio(&mut h.audio);
        1
    })
}

#[cfg(target_os = "android")]
#[repr(C)]
struct BitmapInfo {
    width: u32,
    height: u32,
    stride: u32,
    format: i32,
    flags: u32,
}

#[cfg(target_os = "android")]
#[link(name = "jnigraphics")]
extern "C" {
    fn AndroidBitmap_getInfo(env: Env, bitmap: JObject, info: *mut BitmapInfo) -> i32;
    fn AndroidBitmap_lockPixels(env: Env, bitmap: JObject, addr: *mut *mut c_void) -> i32;
    fn AndroidBitmap_unlockPixels(env: Env, bitmap: JObject) -> i32;
}

/// blit(handle, bitmap) : la dernière image de runFrame copiée droit dans `bitmap` (ARGB_8888 de la taille
/// de l'image), sans tampon intermédiaire ; faux si la taille ne convient pas.
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_blit(env: Env, _: JObject, h: i64, bitmap: JObject) -> u8 {
    let Some(h) = handle(h) else { return 0 };
    let mut info = BitmapInfo { width: 0, height: 0, stride: 0, format: 0, flags: 0 };
    // Format 1 : RGBA 8888.
    if AndroidBitmap_getInfo(env, bitmap, &mut info) != 0 || info.format != 1 {
        return 0;
    }
    let (w, rows) = (info.width as usize, info.height as usize);
    let mut dst: *mut c_void = std::ptr::null_mut();
    if AndroidBitmap_lockPixels(env, bitmap, &mut dst) != 0 || dst.is_null() {
        return 0;
    }
    let ok = guard(0, || {
        let px: &[u32] = if h.shown_scaled { &h.scaled } else { h.machine.frame() };
        if px.len() < w * rows {
            return 0;
        }
        for y in 0..rows {
            std::ptr::copy_nonoverlapping(px.as_ptr().add(y * w) as *const u8, (dst as *mut u8).add(y * info.stride as usize), w * 4);
        }
        1
    });
    AndroidBitmap_unlockPixels(env, bitmap);
    ok
}

/// audio(handle, out) : échantillons accumulés copiés dans `out` (ByteBuffer direct de i16) ; rend leur nombre.
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_audio(env: Env, _: JObject, h: i64, out: JObject) -> i32 {
    let Some(h) = handle(h) else { return 0 };
    let (dst, cap) = buffer(env, out);
    let n = h.audio.len().min(cap / 2);
    if !dst.is_null() && n > 0 {
        std::ptr::copy_nonoverlapping(h.audio.as_ptr() as *const u8, dst, n * 2);
    }
    h.audio.drain(..n);
    // Retard borné : ce qui n'a pas pu être lu est abandonné.
    if h.audio.len() > 48_000 {
        h.audio.clear();
    }
    n as i32
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_flush(_: Env, _: JObject, h: i64) {
    if let Some(h) = handle(h) {
        guard((), || h.machine.flush());
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_stats(env: Env, _: JObject, h: i64) -> JObject {
    let s = handle(h).map(|h| h.machine.stats()).unwrap_or_default();
    new_string(env, &s)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_close(_: Env, _: JObject, h: i64) {
    if h != 0 {
        let mut b = Box::from_raw(h as *mut Handle);
        guard((), || b.machine.flush());
    }
}

// --- Affichage sur le processeur graphique (Nintendo 64) ---------------------------------------------
// Désigné par son propre entier : le fil de l'affichage s'en sert pendant que celui de l'émulation fait
// tourner la machine.

type View = std::sync::Arc<crate::gpu_view::GpuView>;
unsafe fn view<'a>(v: i64) -> Option<&'a View> {
    (v as *const View).as_ref()
}

#[link(name = "android")]
extern "C" {
    fn ANativeWindow_fromSurface(env: Env, surface: JObject) -> *mut c_void;
    fn ANativeWindow_release(window: *mut c_void);
}

/// gpuView(handle) : affichage sur le processeur graphique (les images n'en reviennent plus), ou 0.
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_gpuView(_: Env, _: JObject, h: i64) -> i64 {
    let Some(h) = handle(h) else { return 0 };
    guard(0, || match h.machine.gpu_view() {
        Some(v) => {
            h.filter = crate::filter::Filter::None;
            Box::into_raw(Box::new(v)) as i64
        }
        None => 0,
    })
}
/// viewAttach(view, surface, largeur, hauteur) : images montrées dans cette surface ; faux (lastError) sinon.
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_viewAttach(env: Env, _: JObject, v: i64, surface: JObject, w: i32, h: i32) -> u8 {
    let Some(v) = view(v) else { return 0 };
    let win = ANativeWindow_fromSurface(env, surface);
    if win.is_null() {
        set_error("surface sans fenêtre".into());
        return 0;
    }
    let addr = win as usize;
    guard(0, || match v.attach(crate::gpu_view::Window::Android(win), w.max(1) as u32, h.max(1) as u32, Some(Box::new(move || ANativeWindow_release(addr as *mut c_void)))) {
        Ok(()) => 1,
        Err(e) => {
            set_error(e);
            0
        }
    })
}
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_viewResize(_: Env, _: JObject, v: i64, w: i32, h: i32) {
    if let Some(v) = view(v) {
        guard((), || v.resize(w.max(1) as u32, h.max(1) as u32));
    }
}
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_viewDetach(_: Env, _: JObject, v: i64) {
    if let Some(v) = view(v) {
        guard((), || v.detach());
    }
}
/// viewCapture(view, emplacement) : dernière image rangée (fil de l'émulation, après runFrame).
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_viewCapture(_: Env, _: JObject, v: i64, slot: i32) {
    if let Some(v) = view(v) {
        guard((), || v.capture(slot.max(0) as usize));
    }
}
/// viewShow(view, emplacement, filtre, x, y, largeur, hauteur) : image montrée (fil de l'affichage).
/// Filtre : 0 plus proche voisin, 1 bilinéaire, k ≥ 2 plus proche voisin ×k + bilinéaire.
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_viewShow(_: Env, _: JObject, v: i64, slot: i32, filter: i32, x: f32, y: f32, w: f32, h: f32) -> u8 {
    let Some(v) = view(v) else { return 0 };
    guard(0, || v.show(slot.max(0) as usize, filter.max(0) as u32, [x, y, w, h]) as u8)
}
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_viewRelease(_: Env, _: JObject, v: i64) {
    if v != 0 {
        let b = Box::from_raw(v as *mut View);
        b.detach();
    }
}
