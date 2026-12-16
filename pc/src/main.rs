//! RomCloud Emu pour PC : fenêtre Windows autour du moteur de romcloud-emu. Le code des jeux est
//! recompilé en x86-64 (Cranelift) ; le code traduit est gardé dans le dossier de chaque jeu.
//!
//! Une seule boucle (fil principal) : messages de la fenêtre, manettes, puis une image du jeu à l'heure
//! prévue. La cadence suit l'horloge de l'ordinateur et se règle doucement sur le son encore à jouer.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod archive;
mod audio;
mod choice;
mod input;
mod settings;
mod systems;

use std::cell::RefCell;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use romcloud_emu::filter::{self, Filter};
use romcloud_emu::Machine;
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::Media::timeBeginPeriod;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Controls::Dialogs::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;
use windows_sys::Win32::UI::Shell::{DragAcceptFiles, DragFinish, DragQueryFileW, HDROP};
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use audio::Audio;
use input::Input;
use settings::Settings;
use systems::System;

const APP: &str = "RomCloud Emu";
/// Son d'avance visé (secondes).
const AUDIO_LATENCY: f64 = 0.06;

// Commandes des menus.
const ID_OPEN: usize = 100;
const ID_CLOSE: usize = 101;
const ID_QUIT: usize = 102;
const ID_BIOS: usize = 103;
const ID_RECENT: usize = 110; // 110..120
const ID_PAUSE: usize = 200;
const ID_RESET: usize = 201;
const ID_INFO: usize = 202;
const ID_DISC: usize = 240; // 240..250
const ID_SYSTEM: usize = 210; // rouvrir le jeu avec un autre moteur
const ID_FILTER: usize = 300; // 300..314
const ID_SCALE: usize = 340; // 340..345
const ID_RELIEF: usize = 350;
const ID_AUTOSCALE: usize = 354;
const ID_SMOOTH2D: usize = 351; // 351..354 : aucun, bilinéaire, xBRZ
const ID_FULLSCREEN: usize = 320;
const ID_SIZE: usize = 330; // 331..335 : ×1..×5
const ID_KEYS: usize = 400;
const ID_KEYS_RESET: usize = 401;
const ID_HELP: usize = 500;

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn message(hwnd: HWND, text: &str, error: bool) {
    let flags = if error { MB_ICONERROR } else { MB_ICONINFORMATION };
    unsafe { MessageBoxW(hwnd, wide(text).as_ptr(), wide(APP).as_ptr(), MB_OK | flags) };
}

// ---------------------------------------------------------------------------------------------------
// Événements reçus par la fenêtre, traités par la boucle (la procédure de fenêtre ne touche pas à l'appli).

enum Event {
    Key { code: u32, vk: u32, down: bool, repeat: bool },
    Command(usize),
    Drop(String),
    FocusLost,
    Close,
}

/// Ce qui est montré dans la fenêtre : dernière image (BGRX), et textes par-dessus.
#[derive(Default)]
struct View {
    pixels: Vec<u32>,
    w: usize,
    h: usize,
    aspect: f32,
    smooth: bool,
    /// Texte au centre (pas de jeu, traduction en cours).
    center: String,
    /// Bandeau en haut (pause, réglage des touches).
    banner: String,
    font: HFONT,
}

thread_local! {
    static EVENTS: RefCell<VecDeque<Event>> = const { RefCell::new(VecDeque::new()) };
    /// Bouton gauche de la souris enfoncé dans la fenêtre (écran tactile).
    static PEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static VIEW: RefCell<View> = RefCell::new(View::default());
}

fn push(e: Event) {
    EVENTS.with(|q| q.borrow_mut().push_back(e));
}

unsafe fn paint(hwnd: HWND, hdc: HDC) {
    VIEW.with(|v| {
        let v = v.borrow();
        let mut rc: RECT = std::mem::zeroed();
        GetClientRect(hwnd, &mut rc);
        let (cw, ch) = (rc.right, rc.bottom);
        let black = GetStockObject(BLACK_BRUSH) as HBRUSH;
        if v.w == 0 || !v.center.is_empty() {
            FillRect(hdc, &rc, black);
        } else {
            let (x, y, dw, dh) = image_rect(cw, ch, v.aspect);
            for r in [
                RECT { left: 0, top: 0, right: cw, bottom: y },
                RECT { left: 0, top: y + dh, right: cw, bottom: ch },
                RECT { left: 0, top: y, right: x, bottom: y + dh },
                RECT { left: x + dw, top: y, right: cw, bottom: y + dh },
            ] {
                if r.right > r.left && r.bottom > r.top {
                    FillRect(hdc, &r, black);
                }
            }
            let mut bmi: BITMAPINFO = std::mem::zeroed();
            bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
            bmi.bmiHeader.biWidth = v.w as i32;
            bmi.bmiHeader.biHeight = -(v.h as i32);
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB;
            SetStretchBltMode(hdc, if v.smooth { HALFTONE } else { COLORONCOLOR });
            SetBrushOrgEx(hdc, 0, 0, std::ptr::null_mut());
            StretchDIBits(hdc, x, y, dw, dh, 0, 0, v.w as i32, v.h as i32, v.pixels.as_ptr() as *const _, &bmi, DIB_RGB_COLORS, SRCCOPY);
        }
        let old = SelectObject(hdc, v.font as HGDIOBJ);
        SetTextColor(hdc, 0x00FF_FFFF);
        SetBkColor(hdc, 0);
        if !v.center.is_empty() {
            let t: Vec<u16> = v.center.encode_utf16().collect();
            let mut r = RECT { left: 20, top: 0, right: cw - 20, bottom: ch };
            let mut m = r;
            let h = DrawTextW(hdc, t.as_ptr(), t.len() as i32, &mut m, DT_CENTER | DT_WORDBREAK | DT_CALCRECT);
            r.top = (ch - h) / 2;
            DrawTextW(hdc, t.as_ptr(), t.len() as i32, &mut r, DT_CENTER | DT_WORDBREAK);
        }
        if !v.banner.is_empty() {
            let t: Vec<u16> = v.banner.encode_utf16().collect();
            let mut r = RECT { left: 0, top: 8, right: cw, bottom: ch };
            DrawTextW(hdc, t.as_ptr(), t.len() as i32, &mut r, DT_CENTER | DT_WORDBREAK);
        }
        SelectObject(hdc, old);
    });
}

/// Image la plus grande possible au rapport du système dans la zone cliente, bandes noires autour.
fn image_rect(cw: i32, ch: i32, aspect: f32) -> (i32, i32, i32, i32) {
    let (mut dw, mut dh) = (cw, (cw as f32 / aspect) as i32);
    if dh > ch {
        dh = ch;
        dw = (ch as f32 * aspect) as i32;
    }
    ((cw - dw) / 2, (ch - dh) / 2, dw, dh)
}

/// Fenêtre enfant de l'affichage sur le processeur graphique : ne dessine rien elle-même, ne prend ni
/// clavier ni souris (désactivée : tout va à la fenêtre principale).
unsafe extern "system" fn gpu_wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    match msg {
        WM_ERASEBKGND => 1,
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = std::mem::zeroed();
            BeginPaint(hwnd, &mut ps);
            EndPaint(hwnd, &ps);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

unsafe fn repaint(hwnd: HWND) {
    let hdc = GetDC(hwnd);
    paint(hwnd, hdc);
    ReleaseDC(hwnd, hdc);
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    match msg {
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = std::mem::zeroed();
            let hdc = BeginPaint(hwnd, &mut ps);
            paint(hwnd, hdc);
            EndPaint(hwnd, &ps);
            0
        }
        WM_ERASEBKGND => 1,
        WM_KEYDOWN | WM_KEYUP => {
            push(Event::Key { code: input::key_code(lp), vk: wp as u32, down: msg == WM_KEYDOWN, repeat: lp & (1 << 30) != 0 && msg == WM_KEYDOWN });
            0
        }
        WM_SYSKEYDOWN if wp as u16 == VK_RETURN => {
            push(Event::Command(ID_FULLSCREEN));
            0
        }
        WM_SYSKEYDOWN | WM_SYSKEYUP if wp as u16 == VK_F10 => 0,
        WM_COMMAND => {
            push(Event::Command(wp & 0xFFFF));
            0
        }
        WM_DROPFILES => {
            let h = wp as HDROP;
            let mut buf = [0u16; 1024];
            let n = DragQueryFileW(h, 0, buf.as_mut_ptr(), buf.len() as u32);
            DragFinish(h);
            if n > 0 {
                push(Event::Drop(String::from_utf16_lossy(&buf[..n as usize])));
            }
            0
        }
        WM_KILLFOCUS => {
            push(Event::FocusLost);
            0
        }
        WM_LBUTTONDOWN => {
            PEN.set(true);
            SetCapture(hwnd);
            0
        }
        WM_LBUTTONUP => {
            PEN.set(false);
            ReleaseCapture();
            0
        }
        WM_SIZE => {
            InvalidateRect(hwnd, std::ptr::null(), 0);
            0
        }
        WM_CLOSE => {
            push(Event::Close);
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

// ---------------------------------------------------------------------------------------------------

struct Game {
    sys: &'static System,
    machine: Box<dyn Machine>,
    name: String,
    path: String,
    dir: PathBuf,
}

/// Affichage sur le processeur graphique (Nintendo 64) : fenêtre enfant où il montre les images, taille
/// de celle-ci, emplacement de la dernière image, montrée ou non (sinon : image relue, peinte par GDI).
struct GpuOut {
    view: std::sync::Arc<romcloud_emu::gpu_view::GpuView>,
    child: HWND,
    size: (i32, i32),
    slot: usize,
    visible: bool,
    /// Filtre : 0 plus proche voisin, 1 bilinéaire, k ≥ 2 plus proche voisin ×k + bilinéaire.
    filter: u32,
}

/// Résolution automatique : durée réelle de 100 images contre celle voulue, fenêtres lentes de suite.
struct AutoScale {
    /// Résolution baissée (None : celle choisie) ; le choix gardé dans les réglages ne change pas.
    lowered: Option<u32>,
    start: Instant,
    end: Instant,
    images: u32,
    wanted: f64,
    slow: u32,
}

impl AutoScale {
    fn new() -> AutoScale {
        let now = Instant::now();
        AutoScale { lowered: None, start: now, end: now, images: 0, wanted: 0.0, slow: 0 }
    }
    fn restart(&mut self, now: Instant) {
        (self.start, self.images, self.wanted, self.slow) = (now, 0, 0.0, 0);
    }
    /// Une image de plus, de durée voulue `period` ; vrai après trois fenêtres lentes de suite (un à-coup de
    /// traduction ou de programmes graphiques ne suffit pas).
    fn image(&mut self, period: f64) -> bool {
        self.images += 1;
        self.wanted += period;
        if self.images < 100 {
            return false;
        }
        let slow = if (self.end - self.start).as_secs_f64() > 1.01 * self.wanted { self.slow + 1 } else { 0 };
        self.restart(self.end);
        self.slow = if slow >= 3 { 0 } else { slow };
        slow >= 3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_scale() {
        let windows = |a: &mut AutoScale, ms: f64, n: usize| -> usize {
            (0..n * 100).filter(|_| { a.end += Duration::from_secs_f64(ms / 1e3); a.image(0.0167) }).count()
        };
        let mut a = AutoScale::new();
        assert_eq!(windows(&mut a, 16.7, 10), 0);
        assert_eq!(windows(&mut a, 20.0, 2), 0);
        assert_eq!(windows(&mut a, 16.7, 1), 0);
        assert_eq!(windows(&mut a, 20.0, 3), 1);
        assert_eq!(windows(&mut a, 20.0, 6), 2);
    }
}

struct App {
    hwnd: HWND,
    gpu: Option<GpuOut>,
    menu: HMENU,
    settings: Settings,
    input: Input,
    audio: Option<Audio>,
    game: Option<Game>,
    /// Dernier fichier ouvert (ou dont l'ouverture a échoué) : rouvert par le menu Système.
    last_path: Option<String>,
    paused: bool,
    fast: bool,
    /// Plein écran : style et position de la fenêtre à rétablir.
    fullscreen: Option<(isize, RECT)>,
    keys: Vec<(u32, String)>,
    /// Réglage des touches : bouton en attente.
    capture: Option<usize>,
    filter: Filter,
    scaled: Vec<u32>,
    tmp: Vec<u32>,
    sound: Vec<i16>,
    deadline: Instant,
    fps_count: u32,
    auto: AutoScale,
    fps_since: Instant,
    fps: f64,
    quit: bool,
}

impl App {
    fn running(&self) -> bool {
        self.game.is_some() && !self.paused && self.capture.is_none()
    }

    fn set_center(&mut self, text: &str) {
        VIEW.with(|v| v.borrow_mut().center = text.to_string());
        unsafe { repaint(self.hwnd) };
        self.show_gpu();
    }

    fn update_banner(&mut self) {
        let text = if let (Some(i), Some(g)) = (self.capture, &self.game) {
            let b = &g.sys.buttons[i];
            let now: Vec<String> = self.keys.iter().filter(|(_, id)| id == b.id).map(|(c, _)| input::name(*c)).collect();
            let now = if now.is_empty() { "aucune".to_string() } else { now.join(", ") };
            format!(
                "Touches de la {} ({}/{}) : appuyez sur la touche ou le bouton pour « {} »\nactuelles : {now}\nÉchap : garder  ·  Retour arrière : effacer",
                g.sys.name,
                i + 1,
                g.sys.buttons.len(),
                b.label
            )
        } else if self.paused && self.game.is_some() {
            "Pause — Échap pour reprendre".to_string()
        } else {
            String::new()
        };
        VIEW.with(|v| v.borrow_mut().banner = text);
        unsafe { repaint(self.hwnd) };
        self.show_gpu();
    }

    fn update_title(&self) {
        let t = match &self.game {
            Some(g) => {
                let state = if self.paused { " — pause".to_string() } else if self.fast { format!(" — accéléré {:.0} i/s", self.fps) } else { format!(" — {:.0} i/s", self.fps) };
                format!("{} ({}){} — {APP}", g.name, g.sys.short, state)
            }
            None => APP.to_string(),
        };
        unsafe { SetWindowTextW(self.hwnd, wide(&t).as_ptr()) };
    }

    // --- menus -------------------------------------------------------------------------------------

    unsafe fn build_menu(&mut self) {
        let bar = CreateMenu();
        let add = |m: HMENU, id: usize, text: &str, flags: u32| {
            AppendMenuW(m, MF_STRING | flags, id, wide(text).as_ptr());
        };
        let sep = |m: HMENU| {
            AppendMenuW(m, MF_SEPARATOR, 0, std::ptr::null());
        };
        let sub = |bar: HMENU, m: HMENU, text: &str| {
            AppendMenuW(bar, MF_POPUP, m as usize, wide(text).as_ptr());
        };
        let check = |on: bool| if on { MF_CHECKED } else { 0 };
        let gray = |on: bool| if on { 0 } else { MF_GRAYED };
        let has_game = self.game.is_some();

        let file = CreatePopupMenu();
        add(file, ID_OPEN, "&Ouvrir un jeu…\tCtrl+O", 0);
        let recent = self.settings.recent();
        if !recent.is_empty() {
            let r = CreatePopupMenu();
            for (i, p) in recent.iter().enumerate().take(10) {
                add(r, ID_RECENT + i, &format!("&{} {}", (i + 1) % 10, p.replace('&', "&&")), 0);
            }
            sub(file, r, "Jeux &récents");
        }
        add(file, ID_BIOS, "Ajouter des fichiers &BIOS…", 0);
        add(file, ID_CLOSE, "&Fermer le jeu", gray(has_game));
        sep(file);
        add(file, ID_QUIT, "&Quitter\tAlt+F4", 0);
        sub(bar, file, "&Fichier");

        let game = CreatePopupMenu();
        add(game, ID_PAUSE, "&Pause\tÉchap", gray(has_game) | check(self.paused));
        add(game, ID_RESET, "&Redémarrer\tF5", gray(has_game));
        add(game, ID_INFO, "&Informations sur la traduction\tF2", gray(has_game));
        sep(game);
        let name = self.game.as_ref().map_or(String::new(), |g| format!(" ({})", g.sys.name));
        add(game, ID_SYSTEM, &format!("&Moteur de recompilation{name}…"), gray(self.last_path.is_some()));
        let discs = self.game.as_ref().map_or(1, |g| g.machine.disc_count());
        if discs > 1 {
            let m = CreatePopupMenu();
            for i in 0..discs.min(10) {
                add(m, ID_DISC + i, &format!("Disque &{}", i + 1), 0);
            }
            sub(game, m, "Changer de &disque");
        }
        sub(bar, game, "&Jeu");

        let view = CreatePopupMenu();
        let filters = CreatePopupMenu();
        let layers = self.game.as_ref().is_some_and(|g| g.sys.layers);
        let current = if has_game { self.filter_pref() } else { -1 };
        let three_d = self.game.as_ref().is_some_and(|g| g.sys.three_d());
        let list = if three_d { systems::FILTERS_3D } else { systems::FILTERS };
        for (i, f) in list.iter().enumerate() {
            add(filters, ID_FILTER + i, f, gray(has_game) | check(current == i as i32));
        }
        if layers {
            for (i, f) in systems::LAYER_FILTERS.iter().enumerate() {
                let idx = systems::FILTERS.len() + i;
                add(filters, ID_FILTER + idx, f, check(current == idx as i32));
            }
        }
        sub(view, filters, "&Lissage des pixels");
        if three_d {
            let scales = CreatePopupMenu();
            let cur = self.scale_pref();
            for (i, (k, name)) in systems::SCALES.iter().enumerate() {
                add(scales, ID_SCALE + i, name, check(cur == *k));
            }
            sep(scales);
            add(scales, ID_AUTOSCALE, "&Baisser la résolution si le jeu ralentit", check(self.autoscale_pref()));
            sub(view, scales, "&Résolution interne");
        }
        if self.game.as_ref().is_some_and(|g| g.sys.texture_options()) {
            let smooth = CreatePopupMenu();
            let cur = self.smooth2d_pref();
            for (i, name) in ["Aucun (console)", "Bilinéaire", "xBRZ"].iter().enumerate() {
                add(smooth, ID_SMOOTH2D + i, name, check(cur == i as u8));
            }
            sub(view, smooth, "Lissage des images &2D");
            add(view, ID_RELIEF, "&Relief des textures (Sobel, lumières du jeu)", check(self.relief_pref()));
        }
        add(view, ID_FULLSCREEN, "&Plein écran\tF11", check(self.fullscreen.is_some()));
        let size = CreatePopupMenu();
        for k in 1..=5 {
            add(size, ID_SIZE + k, &format!("×{k}"), 0);
        }
        sub(view, size, "&Taille de la fenêtre");
        sub(bar, view, "&Affichage");

        let pad = CreatePopupMenu();
        let name = self.game.as_ref().map(|g| g.sys.name).unwrap_or("console");
        add(pad, ID_KEYS, &format!("&Configurer les touches ({name})…"), gray(has_game));
        add(pad, ID_KEYS_RESET, "Touches par &défaut", gray(has_game));
        sub(bar, pad, "&Manette");

        let help = CreatePopupMenu();
        add(help, ID_HELP, "&Touches et raccourcis…\tF1", 0);
        sub(bar, help, "&Aide");

        let old = self.menu;
        self.menu = bar;
        if self.fullscreen.is_none() {
            SetMenu(self.hwnd, bar);
            DrawMenuBar(self.hwnd);
        }
        if !old.is_null() {
            DestroyMenu(old);
        }
    }

    // --- jeux --------------------------------------------------------------------------------------

    fn close_game(&mut self) {
        if let Some(o) = self.gpu.take() {
            o.view.detach();
            unsafe { DestroyWindow(o.child) };
        }
        if let Some(mut g) = self.game.take() {
            let _ = catch_unwind(AssertUnwindSafe(|| g.machine.flush()));
        }
        if let Some(a) = &mut self.audio {
            a.reset();
        }
        self.capture = None;
        self.paused = false;
        VIEW.with(|v| v.borrow_mut().w = 0);
        self.set_center("Fichier ▸ Ouvrir un jeu (Ctrl+O), ou glissez un jeu dans la fenêtre");
        self.update_banner();
        self.update_title();
    }

    fn open(&mut self, path: &str, forced: Option<&'static System>) {
        self.close_game();
        self.last_path = Some(path.to_string());
        let mut r = self.try_open(path, forced);
        // Extension inconnue : le moteur est choisi dans la liste.
        if matches!(&r, Err(e) if e.starts_with("extension inconnue")) {
            r = match choice::choose_system(self.hwnd, "Moteur de recompilation", "Extension non reconnue : choisissez le système qui ouvre ce jeu.", None) {
                Some(i) => self.try_open(path, Some(&systems::ALL[i])),
                None => Ok(()),
            };
        }
        if let Err(e) = r {
            self.set_center("Fichier ▸ Ouvrir un jeu (Ctrl+O), ou glissez un jeu dans la fenêtre");
            message(self.hwnd, &format!("{path}\n\n{e}"), true);
        }
        unsafe { self.build_menu() };
        self.update_title();
    }

    fn try_open(&mut self, path: &str, forced: Option<&'static System>) -> Result<(), String> {
        // Extension partagée par plusieurs consoles (iso, bin…) : le contenu décide s'il est reconnu.
        let forced = forced.or_else(|| romcloud_emu::system::detect(path.as_ref()).and_then(systems::by_id));
        let disc = forced.or_else(|| systems::for_extension(&archive::extension(path))).is_some_and(|s| s.disc);
        let data = if disc { file_head(path) } else { std::fs::read(path) }.map_err(|e| e.to_string())?;
        // Jeu d'arcade : l'archive entière est le jeu.
        let zip = archive::extension(path) == "zip";
        let arcade = zip && !disc && forced.is_none_or(|s| s.id == "arcade") && (forced.is_some() || romcloud_emu::arcade::recognize(data.clone()).is_some());
        let forced = if arcade { systems::by_id("arcade") } else { forced };
        let (name, rom) = if zip && !arcade && !disc {
            archive::zip_find(&data, |n| forced.is_some() || systems::for_extension(&archive::extension(n)).is_some())?
        } else {
            (std::path::Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), data)
        };
        let sys = forced
            .or_else(|| systems::for_extension(&archive::extension(&name)))
            .ok_or("extension inconnue : choisissez le système dans Jeu ▸ Moteur de recompilation.")?;
        let stem = archive::stem(&name);
        let safe: String = stem.chars().map(|c| if c.is_alphanumeric() || " -_.()[]".contains(c) { c } else { '_' }).take(60).collect();
        let dir = settings::root().join("jeux").join(format!("{}-{}-{:016x}", safe.trim(), sys.id, archive::hash(&rom)));
        let first = !dir.exists();
        std::fs::create_dir_all(&dir).map_err(|e| format!("{} : {e}", dir.display()))?;
        self.set_center(&format!("{stem}\n\nPréparation du jeu…"));
        let mut machine = catch_unwind(AssertUnwindSafe(|| if disc || arcade { romcloud_emu::system::open_path(sys.id, path.as_ref(), Some(&dir), true) } else { romcloud_emu::open(sys.id, rom, Some(&dir), true) }))
            .map_err(|_| "erreur interne du moteur".to_string())??;
        if first {
            // Comme à l'import sur Android : le code que l'on peut atteindre est traduit d'avance.
            self.set_center(&format!("{stem}\n\nTraduction du code du jeu…"));
            let _ = catch_unwind(AssertUnwindSafe(|| machine.precompile()));
        }
        let info = machine.info();
        if self.audio.as_ref().is_none_or(|a| a.rate != info.sample_rate) {
            self.audio = None;
            self.audio = Audio::open(info.sample_rate);
        }
        if let Some(a) = &mut self.audio {
            a.push(&vec![0i16; (info.sample_rate as f64 * AUDIO_LATENCY) as usize * 2]);
        }
        self.keys = self.settings.keys(sys);
        // Console 3D : images montrées par le processeur graphique, sans relecture.
        if let Some(view) = machine.gpu_view() {
            unsafe {
                let mut rc: RECT = std::mem::zeroed();
                GetClientRect(self.hwnd, &mut rc);
                let class = wide("RomCloudEmuGpu");
                let child = CreateWindowExW(0, class.as_ptr(), std::ptr::null(), WS_CHILD | WS_DISABLED, 0, 0, rc.right.max(1), rc.bottom.max(1), self.hwnd, std::ptr::null_mut(), GetModuleHandleW(std::ptr::null()), std::ptr::null());
                if !child.is_null() {
                    if let Err(e) = view.attach(romcloud_emu::gpu_view::Window::Win32(child as isize), rc.right.max(1) as u32, rc.bottom.max(1) as u32, None) {
                        eprintln!("affichage sur le processeur graphique : {e} (images relues)");
                    }
                }
                self.gpu = Some(GpuOut { view, child, size: (rc.right, rc.bottom), slot: 0, visible: false, filter: 1 });
            }
        }
        self.game = Some(Game { sys, machine, name: stem, path: path.to_string(), dir });
        self.apply_filter();
        self.settings.add_recent(path);
        self.set_center("");
        self.deadline = Instant::now();
        self.fps_since = Instant::now();
        self.fps_count = 0;
        self.auto = AutoScale::new();
        Ok(())
    }

    /// Choix gardé pour le système du jeu (en 3D : bilinéaire par défaut, un choix hors liste aussi).
    fn filter_pref(&self) -> i32 {
        let Some(g) = &self.game else { return 0 };
        if g.sys.three_d() {
            let v = self.settings.int(&format!("filtre.{}", g.sys.id), 1);
            if v >= systems::FILTERS_3D.len() as i32 { 1 } else { v }
        } else {
            self.settings.int(&format!("filtre.{}", g.sys.id), 0)
        }
    }

    /// Résolution interne gardée pour le système du jeu (1 : console).
    fn scale_pref(&self) -> u32 {
        let Some(g) = &self.game else { return 1 };
        let k = self.settings.int(&format!("résolution.{}", g.sys.id), 1) as u32;
        if systems::SCALES.iter().any(|s| s.0 == k) { k } else { 1 }
    }

    /// Résolution baissée d'elle-même quand le jeu ralentit, par système (non par défaut).
    fn autoscale_pref(&self) -> bool {
        self.game.as_ref().is_some_and(|g| self.settings.int(&format!("résolution auto.{}", g.sys.id), 0) != 0)
    }

    /// Lissage des images 2D gardé pour le système du jeu (non par défaut).
    fn smooth2d_pref(&self) -> u8 {
        let Some(g) = &self.game else { return 0 };
        self.settings.int(&format!("lissage2d.{}", g.sys.id), 0).clamp(0, 2) as u8
    }

    /// Relief des textures gardé pour le système du jeu (non par défaut).
    fn relief_pref(&self) -> bool {
        let Some(g) = &self.game else { return false };
        self.settings.int(&format!("relief.{}", g.sys.id), 0) != 0
    }

    fn apply_filter(&mut self) {
        let i = self.filter_pref();
        let scale = self.auto.lowered.unwrap_or(self.scale_pref());
        let relief = self.relief_pref();
        let smooth2d = self.smooth2d_pref();
        if let Some(g) = &mut self.game {
            g.machine.set_internal_scale(scale);
            g.machine.set_texture_relief(relief);
            g.machine.set_smooth_2d(smooth2d);
        }
        let Some(g) = &mut self.game else { return };
        let i = if !g.sys.layers && !g.sys.three_d() && i >= systems::FILTERS.len() as i32 { 0 } else { i };
        if let Some(o) = &mut self.gpu {
            o.filter = i.max(0) as u32;
        }
        self.filter = if self.gpu.is_some() {
            Filter::None
        } else if g.sys.three_d() {
            if i >= 2 { Filter::Nearest(i as u8) } else { Filter::None }
        } else {
            Filter::from_index(i)
        };
        g.machine.set_layer_capture(matches!(self.filter, Filter::XbrzLayers(_)));
        let aspect = g.sys.aspect;
        VIEW.with(|v| {
            let mut v = v.borrow_mut();
            v.smooth = i != 0;
            v.aspect = aspect;
        });
    }

    // --- une image ---------------------------------------------------------------------------------

    fn buttons(&self) -> u32 {
        let Some(g) = &self.game else { return 0 };
        let keys = self.keys
            .iter()
            .filter(|(c, _)| self.input.held(*c))
            .filter_map(|(_, b)| g.sys.button(b))
            .fold(0, |m, b| m | b.bit);
        let keys = if g.sys.analog { keys | (self.input.stick.0 as u8 as u32) << 16 | (self.input.stick.1 as u8 as u32) << 24 } else { keys };
        let pen = if g.sys.touch { self.pen(g.sys) } else { 0 };
        // Doigt posé : ses bits prennent la place de ceux des sticks.
        if pen != 0 { keys & if g.sys.id == "wiiu" { 0x7FFF } else { 0xFFF } | pen } else { keys }
    }

    /// Stylet : souris au-dessus de la moitié basse de l'image, bouton gauche enfoncé.
    fn pen(&self, sys: &System) -> u32 {
        if !PEN.get() {
            return 0;
        }
        let (mut p, mut rc) = (POINT { x: 0, y: 0 }, RECT { left: 0, top: 0, right: 0, bottom: 0 });
        unsafe {
            GetCursorPos(&mut p);
            ScreenToClient(self.hwnd, &mut p);
            GetClientRect(self.hwnd, &mut rc);
        }
        let (x, y, w, h) = image_rect(rc.right, rc.bottom, sys.aspect);
        // Toute l'image (PS Vita, Wii U), ou sa moitié basse (DS).
        let full = sys.id != "nds";
        let (fx, fy) = ((p.x - x) as f32 / w.max(1) as f32, (p.y - y) as f32 / h.max(1) as f32);
        let fy = if full { fy } else { fy * 2.0 - 1.0 };
        if (0.0..1.0).contains(&fx) && (0.0..1.0).contains(&fy) { systems::touch_mask(sys, fx, fy) } else { 0 }
    }

    /// Une image si c'est l'heure ; sinon attend (en restant à l'écoute des messages).
    fn step(&mut self) {
        let now = Instant::now();
        if !self.fast && now < self.deadline {
            let ms = (self.deadline - now).as_millis() as u32;
            if ms > 0 {
                unsafe { MsgWaitForMultipleObjects(0, std::ptr::null(), 0, ms, QS_ALLINPUT) };
            }
            self.auto.end = Instant::now();
            return;
        }
        // Pause, menu ouvert, fenêtre déplacée, jeu accéléré : mesure à reprendre.
        if self.fast || now - self.auto.end > Duration::from_millis(100) {
            self.auto.restart(now);
        }
        let buttons = self.buttons();
        let t_run = Instant::now();
        let g = self.game.as_mut().unwrap();
        let ok = catch_unwind(AssertUnwindSafe(|| g.machine.run_frame(buttons))).is_ok();
        let run_ms = t_run.elapsed().as_secs_f64() * 1e3;
        if !ok {
            let name = g.name.clone();
            self.close_game();
            message(self.hwnd, &format!("{name} : erreur interne du moteur, jeu arrêté."), true);
            unsafe { self.build_menu() };
            return;
        }
        let info = g.machine.info();
        self.sound.clear();
        g.machine.take_audio(&mut self.sound);
        // Cadence : période de la console, ajustée de ±2 % selon le son d'avance (horloges différentes).
        let mut period = 1.0 / info.fps.max(1.0);
        if let Some(a) = &mut self.audio {
            if !self.fast {
                a.push(&self.sound);
                if !self.sound.is_empty() {
                    let target = a.rate as f64 * AUDIO_LATENCY;
                    let err = ((a.queued() as f64 - target) / target).clamp(-1.0, 1.0);
                    period *= 1.0 + 0.02 * err;
                }
            }
        }
        self.deadline += Duration::from_secs_f64(period);
        if self.deadline + Duration::from_millis(100) < now || self.fast {
            // En retard (jeu plus lent que la console) ou accéléré : on repart de maintenant.
            self.deadline = now;
        }
        let t_show = Instant::now();
        self.present();
        frame_log(now, run_ms, t_show.elapsed().as_secs_f64() * 1e3);
        self.auto.end = Instant::now();
        if self.auto.image(period) && !self.fast && self.autoscale_pref() {
            let cur = self.auto.lowered.unwrap_or(self.scale_pref());
            if let (Some(k), Some(g)) = (systems::SCALES.iter().map(|s| s.0).filter(|&k| k < cur).max(), &mut self.game) {
                if g.sys.three_d() {
                    self.auto.lowered = Some(k);
                    g.machine.set_internal_scale(k);
                    if std::env::var_os("RCE_FRAME_LOG").is_some() {
                        eprintln!("jeu trop lent : résolution interne ×{k}");
                    }
                }
            }
        }
        self.fps_count += 1;
        let el = self.fps_since.elapsed();
        if el >= Duration::from_secs(1) {
            self.fps = self.fps_count as f64 / el.as_secs_f64();
            self.fps_count = 0;
            self.fps_since = Instant::now();
            self.update_title();
        }
    }

    /// Image sur le processeur graphique : rangée, puis montrée dans la fenêtre enfant ; relue et peinte
    /// par GDI quand un texte la recouvre (pause, réglage des touches) ou sans surface.
    fn present_gpu(&mut self) {
        let Some(o) = &mut self.gpu else { return };
        o.slot = (o.slot + 1) % romcloud_emu::gpu_view::SLOTS;
        o.view.capture(o.slot);
        self.show_gpu();
    }

    fn show_gpu(&mut self) {
        let Some(o) = &mut self.gpu else { return };
        let (text, aspect) = VIEW.with(|v| {
            let v = v.borrow();
            (!v.center.is_empty() || !v.banner.is_empty(), v.aspect)
        });
        let direct = !text && o.view.attached();
        unsafe {
            if direct != o.visible {
                ShowWindow(o.child, if direct { SW_SHOWNA } else { SW_HIDE });
                o.visible = direct;
            }
            if direct {
                let mut rc: RECT = std::mem::zeroed();
                GetClientRect(self.hwnd, &mut rc);
                let (cw, ch) = (rc.right.max(1), rc.bottom.max(1));
                if (cw, ch) != o.size {
                    MoveWindow(o.child, 0, 0, cw, ch, 0);
                    o.view.resize(cw as u32, ch as u32);
                    o.size = (cw, ch);
                }
                let (x, y, dw, dh) = image_rect(cw, ch, aspect);
                o.view.show(o.slot, o.filter, [x as f32, y as f32, dw as f32, dh as f32]);
                return;
            }
        }
        // Image relue pour GDI (lissée par celui-ci si un filtre est choisi).
        if let Some((px, w, h)) = o.view.read(o.slot) {
            VIEW.with(|v| {
                let mut v = v.borrow_mut();
                v.w = w as usize;
                v.h = h as usize;
                v.pixels.clear();
                v.pixels.extend(px.iter().map(|&p| ((p & 0xFF) << 16) | (p & 0xFF00) | ((p >> 16) & 0xFF)));
            });
        }
        unsafe { repaint(self.hwnd) };
    }

    fn present(&mut self) {
        if self.gpu.is_some() {
            return self.present_gpu();
        }
        let Some(g) = &mut self.game else { return };
        let info = g.machine.info();
        let (w, h) = (info.width as usize, info.height as usize);
        let (px, w, h): (&[u32], usize, usize) = match self.filter {
            Filter::XbrzLayers(n) => match g.machine.render_layers(n as usize, &mut self.scaled) {
                Some((w, h)) => (&self.scaled, w, h),
                None => {
                    let (w, h) = filter::apply(Filter::Xbrz(n), g.machine.frame(), w, h, &mut self.scaled, &mut self.tmp);
                    (&self.scaled, w, h)
                }
            },
            Filter::None => (g.machine.frame(), w, h),
            f => {
                let (w, h) = filter::apply(f, g.machine.frame(), w, h, &mut self.scaled, &mut self.tmp);
                (&self.scaled, w, h)
            }
        };
        VIEW.with(|v| {
            let mut v = v.borrow_mut();
            v.w = w;
            v.h = h;
            v.pixels.clear();
            // 0xAABBGGRR (moteur) → 0x00RRGGBB (Windows).
            v.pixels.extend(px[..w * h].iter().map(|&p| ((p & 0xFF) << 16) | (p & 0xFF00) | ((p >> 16) & 0xFF)));
        });
        unsafe { repaint(self.hwnd) };
    }

    // --- fenêtre -----------------------------------------------------------------------------------

    unsafe fn toggle_fullscreen(&mut self) {
        match self.fullscreen.take() {
            Some((style, rc)) => {
                SetWindowLongPtrW(self.hwnd, GWL_STYLE, style);
                SetMenu(self.hwnd, self.menu);
                SetWindowPos(self.hwnd, std::ptr::null_mut(), rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top, SWP_NOZORDER | SWP_FRAMECHANGED);
                ShowCursor(1);
            }
            None => {
                let style = GetWindowLongPtrW(self.hwnd, GWL_STYLE);
                let mut rc: RECT = std::mem::zeroed();
                GetWindowRect(self.hwnd, &mut rc);
                let mut mi: MONITORINFO = std::mem::zeroed();
                mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
                GetMonitorInfoW(MonitorFromWindow(self.hwnd, MONITOR_DEFAULTTONEAREST), &mut mi);
                self.fullscreen = Some((style, rc));
                SetMenu(self.hwnd, std::ptr::null_mut());
                SetWindowLongPtrW(self.hwnd, GWL_STYLE, (WS_POPUP | WS_VISIBLE) as isize);
                let m = mi.rcMonitor;
                SetWindowPos(self.hwnd, HWND_TOP, m.left, m.top, m.right - m.left, m.bottom - m.top, SWP_FRAMECHANGED);
                ShowCursor(0);
            }
        }
        self.build_menu();
    }

    unsafe fn set_size(&mut self, k: i32) {
        if self.fullscreen.is_some() {
            self.toggle_fullscreen();
        }
        let (w, h) = match &self.game {
            Some(g) => {
                let h = g.machine.info().height as i32;
                ((h as f32 * g.sys.aspect).round() as i32, h)
            }
            None => (320, 240),
        };
        let mut rc = RECT { left: 0, top: 0, right: w * k, bottom: h * k };
        AdjustWindowRectEx(&mut rc, WS_OVERLAPPEDWINDOW, 1, 0);
        SetWindowPos(self.hwnd, std::ptr::null_mut(), 0, 0, rc.right - rc.left, rc.bottom - rc.top, SWP_NOMOVE | SWP_NOZORDER);
        self.settings.set("taille", k.to_string());
    }

    fn choose_file(&self) -> Option<String> {
        let mut exts: Vec<String> = systems::ALL.iter().flat_map(|s| s.extensions.iter().map(|e| format!("*.{e}"))).collect();
        exts.push("*.zip".into());
        exts.dedup();
        let mut filter: Vec<u16> = Vec::new();
        let mut part = |s: &str| {
            filter.extend(s.encode_utf16());
            filter.push(0);
        };
        part("Jeux");
        part(&exts.join(";"));
        for s in systems::ALL.iter().filter(|s| !s.extensions.is_empty()) {
            part(s.name);
            part(&s.extensions.iter().map(|e| format!("*.{e}")).collect::<Vec<_>>().join(";"));
        }
        part("Tous les fichiers");
        part("*.*");
        filter.push(0);
        let mut file = [0u16; 2048];
        let mut ofn: OPENFILENAMEW = unsafe { std::mem::zeroed() };
        ofn.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
        ofn.hwndOwner = self.hwnd;
        ofn.lpstrFilter = filter.as_ptr();
        ofn.lpstrFile = file.as_mut_ptr();
        ofn.nMaxFile = file.len() as u32;
        ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_HIDEREADONLY;
        let title = wide("Ouvrir un jeu");
        ofn.lpstrTitle = title.as_ptr();
        if unsafe { GetOpenFileNameW(&mut ofn) } == 0 {
            return None;
        }
        let n = file.iter().position(|&c| c == 0).unwrap_or(0);
        Some(String::from_utf16_lossy(&file[..n]))
    }

    /// Fichiers BIOS choisis (plusieurs à la fois).
    fn choose_bios(&self) -> Vec<String> {
        let mut file = vec![0u16; 16384];
        let filter: Vec<u16> = "Tous les fichiers\0*.*\0\0".encode_utf16().collect();
        let title = wide("Ajouter des fichiers BIOS");
        let mut ofn: OPENFILENAMEW = unsafe { std::mem::zeroed() };
        ofn.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
        ofn.hwndOwner = self.hwnd;
        ofn.lpstrFilter = filter.as_ptr();
        ofn.lpstrFile = file.as_mut_ptr();
        ofn.nMaxFile = file.len() as u32;
        ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_HIDEREADONLY | OFN_ALLOWMULTISELECT | OFN_EXPLORER;
        ofn.lpstrTitle = title.as_ptr();
        if unsafe { GetOpenFileNameW(&mut ofn) } == 0 {
            return Vec::new();
        }
        // Un fichier : son chemin ; plusieurs : le dossier, puis chaque nom.
        let parts: Vec<String> = file.split(|&c| c == 0).take_while(|p| !p.is_empty()).map(String::from_utf16_lossy).collect();
        match parts.split_first() {
            Some((dir, names)) if !names.is_empty() => names.iter().map(|n| format!("{dir}\\{n}")).collect(),
            _ => parts,
        }
    }

    fn help(&self) -> String {
        let mut s = String::from(
            "Raccourcis\n  Ctrl+O : ouvrir un jeu\n  Échap : pause / reprendre (quitte aussi le plein écran)\n  F11 ou Alt+Entrée : plein écran\n  Tab (maintenu) : accéléré\n  F5 : redémarrer le jeu\n  F2 : informations sur la traduction\n",
        );
        if let Some(g) = &self.game {
            s += &format!("\nTouches de la {} (Manette ▸ Configurer les touches)\n", g.sys.name);
            for b in g.sys.buttons {
                let k: Vec<String> = self.keys.iter().filter(|(_, id)| id == b.id).map(|(c, _)| input::name(*c)).collect();
                s += &format!("  {} : {}\n", b.label, if k.is_empty() { "—".to_string() } else { k.join(", ") });
            }
        } else {
            s += "\nLes touches de chaque console sont montrées ici quand un jeu est ouvert.";
        }
        s
    }

    fn info(&self) -> String {
        let Some(g) = &self.game else { return String::new() };
        let stats = g.machine.stats();
        let dropped = self.audio.as_ref().map(|a| a.dropped).unwrap_or(0);
        format!("{} — {}\n{}\n\nDossier du jeu (code traduit, sauvegardes) :\n{}\n\n{stats}\n\nSon : {} échantillons perdus", g.name, g.sys.name, g.path, g.dir.display(), dropped)
    }

    // --- événements --------------------------------------------------------------------------------

    fn set_paused(&mut self, on: bool) {
        self.paused = on && self.game.is_some();
        if let Some(a) = &mut self.audio {
            a.reset();
        }
        self.deadline = Instant::now();
        self.update_banner();
        self.update_title();
        unsafe { self.build_menu() };
    }

    /// Réglage des touches : `code` associé au bouton attendu (None : garder), puis bouton suivant.
    fn capture_next(&mut self, code: Option<u32>, clear: bool) {
        let (Some(i), Some(g)) = (self.capture, &self.game) else { return };
        let id = g.sys.buttons[i].id.to_string();
        if clear {
            self.keys.retain(|(_, b)| *b != id);
        }
        if let Some(code) = code {
            let pad = code >= input::PAD;
            // Le code ne commande plus que ce bouton ; les anciens codes du même genre de ce bouton sont remplacés.
            self.keys.retain(|(c, b)| *c != code && !(*b == id && (*c >= input::PAD) == pad));
            self.keys.push((code, id));
        }
        let sys = g.sys;
        if i + 1 < sys.buttons.len() {
            self.capture = Some(i + 1);
        } else {
            self.capture = None;
            self.settings.set_keys(sys, &self.keys);
            self.deadline = Instant::now();
        }
        self.update_banner();
    }

    fn handle(&mut self, e: Event) {
        match e {
            Event::Close => {
                self.close_game();
                self.quit = true;
            }
            Event::FocusLost => {
                self.input.release_all();
                PEN.set(false);
                self.fast = false;
            }
            Event::Drop(p) => self.open(&p, None),
            Event::Key { code, vk, down, repeat } => self.key(code, vk as u16, down, repeat),
            Event::Command(id) => self.command(id),
        }
    }

    fn key(&mut self, code: u32, vk: u16, down: bool, repeat: bool) {
        if self.capture.is_some() {
            if down && !repeat {
                match vk {
                    VK_ESCAPE => self.capture_next(None, false),
                    VK_BACK => self.capture_next(None, true),
                    _ => self.capture_next(Some(code), false),
                }
            }
            return;
        }
        let ctrl = unsafe { GetKeyState(VK_CONTROL as i32) } < 0;
        if down && !repeat {
            match vk {
                VK_ESCAPE => {
                    if self.fullscreen.is_some() {
                        unsafe { self.toggle_fullscreen() };
                    }
                    let p = !self.paused;
                    self.set_paused(p);
                    return;
                }
                VK_F11 => return unsafe { self.toggle_fullscreen() },
                VK_F5 => return self.command(ID_RESET),
                VK_F2 => return self.command(ID_INFO),
                VK_F1 => return self.command(ID_HELP),
                0x4F if ctrl => return self.command(ID_OPEN),
                _ => {}
            }
        }
        if vk == VK_TAB {
            self.fast = down;
            if !down {
                if let Some(a) = &mut self.audio {
                    a.reset();
                }
            }
            return;
        }
        if down {
            self.input.keys.insert(code);
        } else {
            self.input.keys.remove(&code);
        }
    }

    fn command(&mut self, id: usize) {
        match id {
            ID_OPEN => {
                let was = self.paused;
                self.paused = true;
                let f = self.choose_file();
                self.paused = was;
                self.deadline = Instant::now();
                if let Some(f) = f {
                    self.open(&f, None);
                }
            }
            ID_CLOSE => {
                self.close_game();
                unsafe { self.build_menu() };
            }
            ID_QUIT => push(Event::Close),
            ID_BIOS => {
                let files = self.choose_bios();
                let dir = settings::bios_dir();
                let done: Vec<String> = files
                    .iter()
                    .filter_map(|f| {
                        let n = std::path::Path::new(f).file_name()?.to_string_lossy().to_ascii_lowercase();
                        std::fs::copy(f, dir.join(&n)).ok().map(|_| n)
                    })
                    .collect();
                if !files.is_empty() {
                    message(self.hwnd, &format!("Fichiers BIOS copiés dans {} :\n{}", dir.display(), done.join("\n")), done.len() < files.len());
                }
                self.deadline = Instant::now();
            }
            _ if (ID_RECENT..ID_RECENT + 10).contains(&id) => {
                if let Some(p) = self.settings.recent().get(id - ID_RECENT).cloned() {
                    self.open(&p, None);
                }
            }
            ID_PAUSE => {
                let p = !self.paused;
                self.set_paused(p);
            }
            ID_RESET => {
                if let Some(g) = &self.game {
                    let (p, s) = (g.path.clone(), g.sys);
                    self.open(&p, Some(s));
                }
            }
            _ if (ID_DISC..ID_DISC + 10).contains(&id) => {
                if let Some(g) = &mut self.game {
                    g.machine.set_disc(id - ID_DISC);
                }
            }
            ID_INFO => {
                if self.game.is_some() {
                    message(self.hwnd, &self.info(), false);
                    self.deadline = Instant::now();
                }
            }
            ID_SYSTEM => {
                if let Some(p) = self.last_path.clone() {
                    let cur = self.game.as_ref().map(|g| g.sys.id).or_else(|| romcloud_emu::system::detect(p.as_ref()));
                    let initial = cur.and_then(|id| systems::ALL.iter().position(|s| s.id == id));
                    if let Some(i) = choice::choose_system(self.hwnd, "Moteur de recompilation", "Système dont le moteur ouvre ce jeu (le jeu est rouvert) :", initial) {
                        self.open(&p, Some(&systems::ALL[i]));
                    }
                }
            }
            _ if (ID_SMOOTH2D..ID_SMOOTH2D + 3).contains(&id) => {
                if let Some(g) = &self.game {
                    let k = format!("lissage2d.{}", g.sys.id);
                    self.settings.set(&k, (id - ID_SMOOTH2D).to_string());
                    self.apply_filter();
                    unsafe { self.build_menu() };
                }
            }
            ID_RELIEF => {
                if let Some(g) = &self.game {
                    let k = format!("relief.{}", g.sys.id);
                    let on = !self.relief_pref();
                    self.settings.set(&k, (on as i32).to_string());
                    self.apply_filter();
                    unsafe { self.build_menu() };
                }
            }
            _ if (ID_SCALE..ID_SCALE + systems::SCALES.len()).contains(&id) => {
                if let Some(g) = &self.game {
                    let k = format!("résolution.{}", g.sys.id);
                    self.settings.set(&k, systems::SCALES[id - ID_SCALE].0.to_string());
                    self.auto = AutoScale::new();
                    self.apply_filter();
                    unsafe { self.build_menu() };
                }
            }
            ID_AUTOSCALE => {
                if let Some(g) = &self.game {
                    let k = format!("résolution auto.{}", g.sys.id);
                    let on = !self.autoscale_pref();
                    self.settings.set(&k, (on as i32).to_string());
                    // Résolution choisie remise.
                    self.auto = AutoScale::new();
                    self.apply_filter();
                    unsafe { self.build_menu() };
                }
            }
            _ if (ID_FILTER..ID_FILTER + 14).contains(&id) => {
                if let Some(g) = &self.game {
                    let k = format!("filtre.{}", g.sys.id);
                    self.settings.set(&k, (id - ID_FILTER).to_string());
                    self.apply_filter();
                    self.present();
                    unsafe { self.build_menu() };
                }
            }
            ID_FULLSCREEN => unsafe { self.toggle_fullscreen() },
            _ if (ID_SIZE + 1..=ID_SIZE + 5).contains(&id) => unsafe { self.set_size((id - ID_SIZE) as i32) },
            ID_KEYS => {
                if self.game.is_some() {
                    self.capture = Some(0);
                    self.input.release_all();
                    if let Some(a) = &mut self.audio {
                        a.reset();
                    }
                    self.update_banner();
                }
            }
            ID_KEYS_RESET => {
                if let Some(g) = &self.game {
                    let sys = g.sys;
                    self.settings.reset_keys(sys);
                    self.keys = self.settings.keys(sys);
                }
            }
            ID_HELP => {
                message(self.hwnd, &self.help(), false);
                self.deadline = Instant::now();
            }
            _ => {}
        }
    }
}

/// Début d'un gros fichier (disque) : sert à reconnaître le jeu sans tout lire.
fn file_head(path: &str) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let f = std::fs::File::open(path)?;
    let mut v = f.metadata()?.len().to_le_bytes().to_vec();
    f.take(1 << 20).read_to_end(&mut v)?;
    Ok(v)
}

fn main() {
    unsafe {
        SetProcessDPIAware();
        timeBeginPeriod(1);
        let hinst = GetModuleHandleW(std::ptr::null());
        let class = wide("RomCloudEmu");
        let wc = WNDCLASSW {
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wndproc),
            hInstance: hinst,
            hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
            hIcon: LoadIconW(std::ptr::null_mut(), IDI_APPLICATION),
            lpszClassName: class.as_ptr(),
            ..std::mem::zeroed()
        };
        RegisterClassW(&wc);
        let gclass = wide("RomCloudEmuGpu");
        let gwc = WNDCLASSW { lpfnWndProc: Some(gpu_wndproc), hInstance: hinst, lpszClassName: gclass.as_ptr(), ..std::mem::zeroed() };
        RegisterClassW(&gwc);
        let settings = Settings::load();
        romcloud_emu::system::set_bios_dir(&settings::bios_dir());
        let k = settings.int("taille", 3).clamp(1, 5);
        let mut rc = RECT { left: 0, top: 0, right: 320 * k, bottom: 240 * k };
        AdjustWindowRectEx(&mut rc, WS_OVERLAPPEDWINDOW, 1, 0);
        let hwnd = CreateWindowExW(
            0,
            class.as_ptr(),
            wide(APP).as_ptr(),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE | WS_CLIPCHILDREN,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rc.right - rc.left,
            rc.bottom - rc.top,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hinst,
            std::ptr::null(),
        );
        if hwnd.is_null() {
            return;
        }
        DragAcceptFiles(hwnd, 1);
        let font = CreateFontW(-22, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, wide("Segoe UI").as_ptr());
        VIEW.with(|v| {
            let mut v = v.borrow_mut();
            v.font = font;
            v.aspect = 4.0 / 3.0;
        });
        let mut app = App {
            hwnd,
            gpu: None,
            menu: std::ptr::null_mut(),
            settings,
            input: Input::new(),
            audio: None,
            game: None,
            last_path: None,
            paused: false,
            fast: false,
            fullscreen: None,
            keys: Vec::new(),
            capture: None,
            filter: Filter::None,
            scaled: Vec::new(),
            tmp: Vec::new(),
            sound: Vec::with_capacity(8192),
            deadline: Instant::now(),
            fps_count: 0,
            auto: AutoScale::new(),
            fps_since: Instant::now(),
            fps: 0.0,
            quit: false,
        };
        app.build_menu();
        app.close_game();
        if let Some(p) = std::env::args().nth(1) {
            app.open(&p, None);
        }

        let mut msg: MSG = std::mem::zeroed();
        loop {
            while PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT {
                    return;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            while let Some(e) = EVENTS.with(|q| q.borrow_mut().pop_front()) {
                app.handle(e);
            }
            if app.quit {
                DestroyWindow(hwnd);
                continue;
            }
            let pressed = app.input.poll();
            if app.capture.is_some() {
                if let Some(&c) = pressed.first() {
                    app.capture_next(Some(c), false);
                }
            } else if pressed.contains(&input::PAD_BACK) && app.input.held(input::PAD_START) || pressed.contains(&input::PAD_START) && app.input.held(input::PAD_BACK) {
                // Back + Start : pause.
                let p = !app.paused;
                app.set_paused(p);
            }
            if app.running() {
                app.step();
            } else {
                MsgWaitForMultipleObjects(0, std::ptr::null(), 0, 16, QS_ALLINPUT);
            }
        }
    }
}

/// Mesure (RCE_FRAME_LOG=1, sortie d'erreur) : toutes les 5 s, écart entre images, temps de l'émulation et
/// de l'affichage (moyenne, pire) et nombre d'écarts de plus de 1,5 période.
fn frame_log(start: Instant, run_ms: f64, show_ms: f64) {
    use std::cell::RefCell;
    struct L {
        on: bool,
        last: Option<Instant>,
        since: Option<Instant>,
        gaps: Vec<f64>,
        run: Vec<f64>,
        show: Vec<f64>,
    }
    thread_local!(static LOG: RefCell<L> = RefCell::new(L { on: std::env::var_os("RCE_FRAME_LOG").is_some(), last: None, since: None, gaps: Vec::new(), run: Vec::new(), show: Vec::new() }));
    LOG.with(|l| {
        let mut l = l.borrow_mut();
        if !l.on {
            return;
        }
        if let Some(p) = l.last {
            let gap = (start - p).as_secs_f64() * 1e3;
            l.gaps.push(gap);
        }
        l.last = Some(start);
        l.run.push(run_ms);
        l.show.push(show_ms);
        let since = *l.since.get_or_insert(start);
        if start - since >= Duration::from_secs(5) && !l.gaps.is_empty() {
            let st = |v: &[f64]| (v.iter().sum::<f64>() / v.len() as f64, v.iter().cloned().fold(0.0, f64::max));
            let (gm, gx) = st(&l.gaps);
            let (rm, rx) = st(&l.run);
            let (sm, sx) = st(&l.show);
            let late = l.gaps.iter().filter(|&&g| g > gm * 1.5).count();
            let mut sorted = l.gaps.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p = |q: f64| sorted[((sorted.len() - 1) as f64 * q) as usize];
            eprintln!("images {} : écart moy {gm:.2} ms (p1 {:.2}, p99 {:.2}, pire {gx:.1}), {late} écarts > 1,5×, émulation moy {rm:.2} pire {rx:.1}, affichage moy {sm:.2} pire {sx:.1}", l.gaps.len(), p(0.01), p(0.99));
            l.gaps.clear();
            l.run.clear();
            l.show.clear();
            l.since = Some(start);
        }
    });
}
