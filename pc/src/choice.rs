//! Choix du moteur de recompilation d'un jeu : petite fenêtre modale avec une liste déroulante de tous les systèmes.
use std::cell::Cell;

use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::EnableWindow;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use crate::systems;

const ID_LIST: usize = 10;

thread_local! {
    /// Réponse : None tant que la fenêtre est ouverte ; Some(None) annulé ; Some(Some(i)) système i.
    static ANSWER: Cell<Option<Option<usize>>> = const { Cell::new(None) };
    static LIST: Cell<HWND> = const { Cell::new(std::ptr::null_mut()) };
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

unsafe extern "system" fn proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    match msg {
        WM_COMMAND => {
            let id = wp & 0xFFFF;
            if id == IDOK as usize {
                let i = SendMessageW(LIST.get(), CB_GETCURSEL, 0, 0);
                ANSWER.set(Some((i >= 0).then_some(i as usize)));
            } else if id == IDCANCEL as usize {
                ANSWER.set(Some(None));
            }
            0
        }
        WM_CLOSE => {
            ANSWER.set(Some(None));
            0
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

/// Fenêtre de choix au-dessus de `owner` ; rend l'indice du système dans `systems::ALL`, ou None si annulé.
pub fn choose_system(owner: HWND, title: &str, text: &str, initial: Option<usize>) -> Option<usize> {
    unsafe {
        let hinst = GetModuleHandleW(std::ptr::null());
        let class = wide("RomCloudEmuChoix");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(proc),
            hInstance: hinst,
            hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
            hbrBackground: (COLOR_BTNFACE + 1) as usize as HBRUSH,
            lpszClassName: class.as_ptr(),
            ..std::mem::zeroed()
        };
        // Déjà enregistrée : refus sans effet.
        RegisterClassW(&wc);
        let (w, h) = (460, 190);
        let mut r: RECT = std::mem::zeroed();
        GetWindowRect(owner, &mut r);
        let (x, y) = (r.left + (r.right - r.left - w) / 2, r.top + (r.bottom - r.top - h) / 2);
        let win = CreateWindowExW(WS_EX_DLGMODALFRAME, class.as_ptr(), wide(title).as_ptr(), WS_POPUP | WS_CAPTION | WS_SYSMENU, x, y, w, h, owner, std::ptr::null_mut(), hinst, std::ptr::null());
        if win.is_null() {
            return None;
        }
        let font = CreateFontW(-15, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, wide("Segoe UI").as_ptr());
        let child = |class: &str, text: &str, style: u32, x: i32, y: i32, cw: i32, ch: i32, id: usize| {
            let c = CreateWindowExW(0, wide(class).as_ptr(), wide(text).as_ptr(), WS_CHILD | WS_VISIBLE | style, x, y, cw, ch, win, id as HMENU, hinst, std::ptr::null());
            SendMessageW(c, WM_SETFONT, font as usize, 1);
            c
        };
        child("STATIC", text, 0, 14, 12, w - 40, 40, 0);
        let list = child("COMBOBOX", "", CBS_DROPDOWNLIST as u32 | WS_VSCROLL | WS_TABSTOP, 14, 56, w - 40, 420, ID_LIST);
        LIST.set(list);
        for (i, s) in systems::ALL.iter().enumerate() {
            let label = if Some(i) == initial { format!("{} (reconnu)", s.name) } else { s.name.to_string() };
            SendMessageW(list, CB_ADDSTRING, 0, wide(&label).as_ptr() as LPARAM);
        }
        SendMessageW(list, CB_SETCURSEL, initial.unwrap_or(0), 0);
        child("BUTTON", "OK", BS_DEFPUSHBUTTON as u32 | WS_TABSTOP, w - 230, h - 80, 90, 28, IDOK as usize);
        child("BUTTON", "Annuler", BS_PUSHBUTTON as u32 | WS_TABSTOP, w - 130, h - 80, 90, 28, IDCANCEL as usize);
        ANSWER.set(None);
        EnableWindow(owner, 0);
        ShowWindow(win, SW_SHOW);
        windows_sys::Win32::UI::Input::KeyboardAndMouse::SetFocus(list);
        let mut m: MSG = std::mem::zeroed();
        while ANSWER.get().is_none() {
            if GetMessageW(&mut m, std::ptr::null_mut(), 0, 0) <= 0 {
                // Fermeture de l'appli : le message reste pour la boucle principale.
                PostQuitMessage(0);
                ANSWER.set(Some(None));
                break;
            }
            // Entrée, Échap et Tab comme dans une boîte de dialogue.
            if IsDialogMessageW(win, &m) == 0 {
                TranslateMessage(&m);
                DispatchMessageW(&m);
            }
        }
        EnableWindow(owner, 1);
        DestroyWindow(win);
        DeleteObject(font);
        SetForegroundWindow(owner);
        ANSWER.get().flatten()
    }
}
