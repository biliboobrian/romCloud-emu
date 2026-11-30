//! Entrées : clavier (codes de position) et manettes XInput (jusqu'à quatre, toutes mêlées).
use std::collections::HashSet;
use std::time::{Duration, Instant};

use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetKeyNameTextW;
use windows_sys::Win32::UI::Input::XboxController::*;

/// Codes des manettes : PAD + n.
pub const PAD: u32 = 0x1000;
pub const PAD_A: u32 = PAD;
pub const PAD_B: u32 = PAD + 1;
pub const PAD_X: u32 = PAD + 2;
pub const PAD_Y: u32 = PAD + 3;
pub const PAD_LB: u32 = PAD + 4;
pub const PAD_RB: u32 = PAD + 5;
pub const PAD_LT: u32 = PAD + 6;
pub const PAD_RT: u32 = PAD + 7;
pub const PAD_BACK: u32 = PAD + 8;
pub const PAD_START: u32 = PAD + 9;
pub const PAD_UP: u32 = PAD + 10;
pub const PAD_DOWN: u32 = PAD + 11;
pub const PAD_LEFT: u32 = PAD + 12;
pub const PAD_RIGHT: u32 = PAD + 13;
pub const PAD_LS_UP: u32 = PAD + 14;
pub const PAD_LS_DOWN: u32 = PAD + 15;
pub const PAD_LS_LEFT: u32 = PAD + 16;
pub const PAD_LS_RIGHT: u32 = PAD + 17;
pub const PAD_RS_UP: u32 = PAD + 18;
pub const PAD_RS_DOWN: u32 = PAD + 19;
pub const PAD_RS_LEFT: u32 = PAD + 20;
pub const PAD_RS_RIGHT: u32 = PAD + 21;
pub const PAD_L3: u32 = PAD + 22;
pub const PAD_R3: u32 = PAD + 23;

const PAD_NAMES: [&str; 24] = [
    "A", "B", "X", "Y", "LB", "RB", "LT", "RT", "Back", "Start", "Croix haut", "Croix bas", "Croix gauche", "Croix droite",
    "Stick G haut", "Stick G bas", "Stick G gauche", "Stick G droite", "Stick D haut", "Stick D bas", "Stick D gauche",
    "Stick D droite", "L3", "R3",
];

/// Code d'une touche du clavier d'après le `lParam` de WM_KEYDOWN (position et bit « étendue »).
pub fn key_code(lparam: isize) -> u32 {
    ((lparam as u32 >> 16) & 0xFF) | (((lparam as u32 >> 24) & 1) << 8)
}

/// Nom lisible d'un code (touche du clavier dans la disposition active, ou bouton de manette).
pub fn name(code: u32) -> String {
    if code >= PAD {
        return format!("Manette {}", PAD_NAMES.get((code - PAD) as usize).unwrap_or(&"?"));
    }
    let lparam = (((code & 0xFF) << 16) | ((code >> 8 & 1) << 24)) as i32;
    let mut buf = [0u16; 64];
    let n = unsafe { GetKeyNameTextW(lparam, buf.as_mut_ptr(), buf.len() as i32) };
    if n > 0 {
        String::from_utf16_lossy(&buf[..n as usize])
    } else {
        format!("touche {code:#x}")
    }
}

pub struct Input {
    pub keys: HashSet<u32>,
    pad: HashSet<u32>,
    /// Stick gauche (x vers la droite, y vers le bas, -127 à 127), zone morte retirée.
    pub stick: (i8, i8),
    connected: [bool; 4],
    last_scan: Option<Instant>,
}

impl Input {
    pub fn new() -> Input {
        Input { keys: HashSet::new(), pad: HashSet::new(), stick: (0, 0), connected: [false; 4], last_scan: None }
    }

    /// Lit les manettes ; rend les boutons qui viennent d'être enfoncés.
    pub fn poll(&mut self) -> Vec<u32> {
        // Les emplacements vides sont lents à interroger : revus toutes les deux secondes.
        let rescan = self.last_scan.is_none_or(|t| t.elapsed() > Duration::from_secs(2));
        if rescan {
            self.last_scan = Some(Instant::now());
        }
        let mut now = HashSet::new();
        self.stick = (0, 0);
        for i in 0..4 {
            if !self.connected[i] && !rescan {
                continue;
            }
            let mut st: XINPUT_STATE = unsafe { std::mem::zeroed() };
            self.connected[i] = unsafe { XInputGetState(i as u32, &mut st) } == 0;
            if self.connected[i] {
                pad_codes(&st.Gamepad, &mut now);
                let (x, y) = (st.Gamepad.sThumbLX as f32 / 32767.0, st.Gamepad.sThumbLY as f32 / 32767.0);
                if x.hypot(y) > 0.12 {
                    self.stick = ((x * 127.0) as i8, (-y * 127.0) as i8);
                }
            }
        }
        let pressed = now.difference(&self.pad).copied().collect();
        self.pad = now;
        pressed
    }

    pub fn held(&self, code: u32) -> bool {
        self.keys.contains(&code) || self.pad.contains(&code)
    }

    pub fn release_all(&mut self) {
        self.keys.clear();
    }
}

fn pad_codes(g: &XINPUT_GAMEPAD, out: &mut HashSet<u32>) {
    let w = g.wButtons;
    let flags = [
        (XINPUT_GAMEPAD_A, PAD_A),
        (XINPUT_GAMEPAD_B, PAD_B),
        (XINPUT_GAMEPAD_X, PAD_X),
        (XINPUT_GAMEPAD_Y, PAD_Y),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, PAD_LB),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, PAD_RB),
        (XINPUT_GAMEPAD_BACK, PAD_BACK),
        (XINPUT_GAMEPAD_START, PAD_START),
        (XINPUT_GAMEPAD_DPAD_UP, PAD_UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, PAD_DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, PAD_LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, PAD_RIGHT),
        (XINPUT_GAMEPAD_LEFT_THUMB, PAD_L3),
        (XINPUT_GAMEPAD_RIGHT_THUMB, PAD_R3),
    ];
    for (f, c) in flags {
        if w & f != 0 {
            out.insert(c);
        }
    }
    let t = XINPUT_GAMEPAD_TRIGGER_THRESHOLD as u8 * 2;
    if g.bLeftTrigger > t {
        out.insert(PAD_LT);
    }
    if g.bRightTrigger > t {
        out.insert(PAD_RT);
    }
    // Sticks : poussés au-delà de la moitié de leur course.
    let stick = |x: i16, y: i16, base: u32, out: &mut HashSet<u32>| {
        const T: i32 = 16000;
        let (x, y) = (x as i32, y as i32);
        if y > T {
            out.insert(base);
        }
        if y < -T {
            out.insert(base + 1);
        }
        if x < -T {
            out.insert(base + 2);
        }
        if x > T {
            out.insert(base + 3);
        }
    };
    stick(g.sThumbLX, g.sThumbLY, PAD_LS_UP, out);
    stick(g.sThumbRX, g.sThumbRY, PAD_RS_UP, out);
}
