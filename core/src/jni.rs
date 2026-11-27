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
        let data = match std::fs::read(&rom) {
            Ok(d) => d,
            Err(e) => {
                set_error(format!("{rom} : {e}"));
                return 0;
            }
        };
        let dir = if dir.is_empty() { None } else { Some(Path::new(&dir)) };
        match system::open(&system, data, dir, recompile != 0) {
            Ok(machine) => Box::into_raw(Box::new(Handle { machine, audio: Vec::with_capacity(8192), filter: Default::default(), scaled: Vec::new(), tmp: Vec::new() })) as i64,
            Err(e) => {
                set_error(e);
                0
            }
        }
    })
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

/// setGpu(handle, on) : dessin sur le processeur graphique ; rend son nom, ou « ! » suivi de la raison
/// de l'échec (le dessin reste alors en logiciel).
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_setGpu(env: Env, _: JObject, h: i64, on: u8) -> JObject {
    let r = match handle(h) {
        Some(h) => guard(Err("erreur interne".to_string()), || h.machine.set_gpu(on != 0)),
        None => Err("jeu fermé".to_string()),
    };
    let s = match r {
        Ok(name) => name,
        Err(e) => format!("!{e}"),
    };
    new_string(env, &s)
}

/// setInternalScale(handle, k) : résolution interne (images en 3D), 1 = celle de la console.
#[no_mangle]
pub unsafe extern "system" fn Java_com_romcloud_emu_Native_setInternalScale(_: Env, _: JObject, h: i64, k: i32) {
    if let Some(h) = handle(h) {
        h.machine.set_internal_scale(k.max(1) as u32);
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
        h.machine.take_audio(&mut h.audio);
        1
    })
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
