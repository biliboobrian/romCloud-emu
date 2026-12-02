//! sceUtility : sauvegardes (sans interface : le choix est automatique), messages, clavier, paramètres.
use super::*;
use std::fs;

#[derive(Default)]
pub struct Dialog {
    pub status: u32,
    pub param: u32,
    pub ticks: u32,
    pub kind: u32,
}

pub struct Util {
    pub dlg: Dialog,
    pub modules: Vec<u32>,
    pub saves: u32,
}
impl Util {
    pub fn new() -> Util {
        Util { dlg: Dialog::default(), modules: Vec::new(), saves: 0 }
    }
}

const K_SAVE: u32 = 1;
const K_MSG: u32 = 2;
const K_OSK: u32 = 3;
const K_NET: u32 = 4;
const K_OTHER: u32 = 5;

fn init(p: &mut Psp, kind: u32) {
    let a = p.a(0);
    if !matches!(p.k.util.dlg.status, 0) {
        return p.ret(0x8011_0001);
    }
    p.k.util.dlg = Dialog { status: 1, param: a, ticks: 0, kind };
    p.ret(0);
    p.eat_us(300);
}
fn status(p: &mut Psp, kind: u32) {
    let d = &mut p.k.util.dlg;
    if d.kind != kind {
        return p.ret(0x8011_0005);
    }
    let s = d.status;
    match s {
        1 => d.status = 2,
        // Le type reste : les lectures suivantes rendent 0 (mesuré sur console).
        4 => d.status = 0,
        _ => {}
    }
    p.ret(s);
}
fn update(p: &mut Psp, kind: u32) {
    let d = &mut p.k.util.dlg;
    if d.kind != kind {
        return p.ret(0x8011_0005);
    }
    if d.status != 2 {
        return p.ret(0x8011_0001);
    }
    d.ticks += 1;
    let (a, n) = (d.param, d.ticks);
    match kind {
        K_SAVE => {
            let r = save_run(p, a);
            p.mem.w32(a + 0x1C, r);
            p.k.util.dlg.status = 3;
        }
        K_MSG => {
            if n > 20 {
                let opt = p.mem.r32(a + 0x23C);
                p.mem.w32(a + 0x1C, 0);
                p.mem.w32(a + 0x30, 0);
                p.mem.w32(a + 0x240, if opt & 0x10 != 0 || opt & 0x20 == 0 { 1 } else { 0 });
                let m = p.mem.cstr(a + 0x3C).unwrap_or_default();
                p.warn(&format!("message : {m}"));
                p.k.util.dlg.status = 3;
            }
        }
        // Clavier ouvert quelques images, comme sur la console (un jeu peut mal prendre une fin immédiate).
        K_OSK if n <= 20 => {}
        K_OSK => {
            // Texte proposé gardé tel quel ; aucun : un nom par défaut (tous les jeux en demandent un).
            let n = p.mem.r32(a + 0x30);
            let d = p.mem.r32(a + 0x34);
            for i in 0..n {
                let f = d + i * 52;
                let (inp, out, max) = (p.mem.r32(f + 28 + 4), p.mem.r32(f + 40), p.mem.r32(f + 36));
                let mut k = 0;
                while k + 1 < max && p.mem.r16(inp + 2 * k) != 0 {
                    p.mem.w16(out + 2 * k, p.mem.r16(inp + 2 * k));
                    k += 1;
                }
                if k == 0 {
                    for c in "PLAYER".encode_utf16().take(max.saturating_sub(1) as usize) {
                        p.mem.w16(out + 2 * k, c);
                        k += 1;
                    }
                }
                p.mem.w16(out + 2 * k, 0);
                // Texte validé (1 : annulé).
                p.mem.w32(f + 44, 2);
            }
            p.mem.w32(a + 0x1C, 0);
            p.k.util.dlg.status = 3;
        }
        _ => {
            p.mem.w32(a + 0x1C, 1);
            p.k.util.dlg.status = 3;
        }
    }
    p.ret(0);
}
fn shutdown(p: &mut Psp, kind: u32) {
    let d = &mut p.k.util.dlg;
    if d.kind != kind {
        return p.ret(0x8011_0005);
    }
    if d.status != 3 {
        return p.ret(0x8011_0001);
    }
    d.status = 4;
    p.ret(0);
}

fn field(p: &Psp, a: u32, n: u32) -> String {
    let d = p.mem.slice(a, n);
    let e = d.iter().position(|&c| c == 0).unwrap_or(d.len());
    String::from_utf8_lossy(&d[..e]).into_owned()
}

/// Dossier d'une sauvegarde.
fn save_dir(p: &Psp, a: u32, name: &str) -> std::path::PathBuf {
    let game = field(p, a + 0x3C, 13);
    let safe: String = format!("{game}{name}").chars().filter(|c| c.is_ascii_alphanumeric() || "-_ ".contains(*c)).collect();
    p.ms_root().join("PSP").join("SAVEDATA").join(safe)
}
fn names(p: &Psp, a: u32) -> Vec<String> {
    let l = p.mem.r32(a + 0x60);
    let mut v = Vec::new();
    if p.mem.valid(l) {
        for i in 0..1024 {
            let s = field(p, l + 20 * i, 20);
            if s.is_empty() {
                break;
            }
            v.push(s);
        }
    }
    v
}

/// Exécute l'opération demandée ; rend son résultat.
fn save_run(p: &mut Psp, a: u32) -> u32 {
    let mode = p.mem.r32(a + 0x30);
    let mut name = field(p, a + 0x4C, 20);
    let list = names(p, a);
    if name == "<>" || name.is_empty() {
        name = String::new();
    }
    if p.debug || p.k.io.trace {
        eprintln!("[save] mode {mode} nom {name} fichier {} liste {list:?}", field(p, a + 0x64, 13));
    }
    let exists = |p: &Psp, n: &str| save_dir(p, a, n).is_dir();
    match mode {
        4 => {
            if let Some(n) = list.iter().find(|n| exists(p, n)) {
                name = n.clone();
            }
        }
        5 => {
            if let Some(n) = list.first() {
                name = n.clone();
            }
        }
        _ => {}
    }
    let file = field(p, a + 0x64, 13);
    let file: String = file.chars().filter(|c| c.is_ascii_alphanumeric() || "-_.".contains(*c)).collect();
    let file = if file.is_empty() { "DATA.BIN".to_string() } else { file };
    let dir = save_dir(p, a, &name);
    let (buf, max, size) = (p.mem.r32(a + 0x74), p.mem.r32(a + 0x78), p.mem.r32(a + 0x7C));
    let load = |p: &mut Psp, e: u32| -> u32 {
        match fs::read(dir.join(&file)) {
            Ok(d) => {
                let n = d.len().min(max as usize);
                p.mem.write(buf, &d[..n]);
                p.mem.w32(a + 0x7C, n as u32);
                p.mem.write_str(a + 0x4C, &name, 20);
                // Titres gardés à côté des données.
                if let Ok(t) = fs::read(dir.join("titles.dat")) {
                    p.mem.write(a + 0x80, &t[..t.len().min(0x500)]);
                }
                0
            }
            Err(_) => e,
        }
    };
    let store = |p: &mut Psp| -> u32 {
        if fs::create_dir_all(&dir).is_err() {
            return 0x8011_0385;
        }
        let d = p.mem.slice(buf, size.min(max.max(size))).to_vec();
        let t = p.mem.slice(a + 0x80, 0x500).to_vec();
        let _ = fs::write(dir.join("titles.dat"), t);
        for (off, n) in [(0x584, "ICON0.PNG"), (0x594, "ICON1.PMF"), (0x5A4, "PIC1.PNG"), (0x5B4, "SND0.AT3")] {
            let (b, s) = (p.mem.r32(a + off), p.mem.r32(a + off + 8));
            if b != 0 && s > 0 && s < 1 << 20 {
                let _ = fs::write(dir.join(n), p.mem.slice(b, s).to_vec());
            }
        }
        if buf != 0 && fs::write(dir.join(&file), d).is_err() {
            return 0x8011_0385;
        }
        p.mem.write_str(a + 0x4C, &name, 20);
        0
    };
    match mode {
        0 | 2 | 4 => load(p, 0x8011_0307),
        1 | 3 | 5 => store(p),
        6 | 7 | 9 | 10 | 21 => {
            if dir.is_dir() && !name.is_empty() {
                let _ = fs::remove_dir_all(&dir);
                0
            } else {
                0x8011_0347
            }
        }
        8 => {
            let (free, data, util) = (p.mem.r32(a + 0x5D0), p.mem.r32(a + 0x5D4), p.mem.r32(a + 0x5D8));
            if p.mem.valid(free) {
                p.mem.w32(free, 0x8000);
                p.mem.w32(free + 4, 0x8000);
                p.mem.w32(free + 8, 0x10_0000);
                p.mem.write_str(free + 12, "1024 MB", 8);
            }
            let mut r = 0;
            if p.mem.valid(data) {
                let n = field(p, data + 16, 20);
                let d = save_dir(p, a, if n.is_empty() { &name } else { &n });
                if d.is_dir() {
                    let kb = dir_size(&d).div_ceil(32768) * 32;
                    p.mem.w32(data + 36, kb / 32);
                    p.mem.w32(data + 40, kb);
                    p.mem.write_str(data + 44, &format!("{kb} KB"), 8);
                    p.mem.w32(data + 52, kb);
                    p.mem.write_str(data + 56, &format!("{kb} KB"), 8);
                } else {
                    r = 0x8011_03C7;
                }
            }
            if p.mem.valid(util) {
                let kb = (size + 0x1000).div_ceil(32768) * 32;
                p.mem.w32(util, kb / 32);
                p.mem.w32(util + 4, kb);
                p.mem.write_str(util + 8, &format!("{kb} KB"), 8);
                p.mem.w32(util + 16, kb);
                p.mem.write_str(util + 20, &format!("{kb} KB"), 8);
            }
            r
        }
        11 => {
            let l = p.mem.r32(a + 0x5F4);
            if p.mem.valid(l) {
                let (max, out) = (p.mem.r32(l), p.mem.r32(l + 8));
                let game = field(p, a + 0x3C, 13);
                let pat = name.clone();
                let mut k = 0;
                let mut all: Vec<String> = fs::read_dir(p.ms_root().join("PSP").join("SAVEDATA")).map(|d| d.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect()).unwrap_or_default();
                all.sort();
                for n in all {
                    let Some(s) = n.strip_prefix(&game) else { continue };
                    if !wild(&pat, s) || k >= max {
                        continue;
                    }
                    let e = out + 72 * k;
                    p.mem.w32(e, 0x11FF);
                    p.mem.slice(e + 4, 48).fill(0);
                    p.mem.write_str(e + 52, s, 20);
                    k += 1;
                }
                p.mem.w32(l + 4, k);
            }
            0
        }
        12 => {
            if !dir.is_dir() {
                return 0x8011_0327;
            }
            let l = p.mem.r32(a + 0x5F8);
            if p.mem.valid(l) {
                let (max, out) = (p.mem.r32(l), p.mem.r32(l + 16));
                let mut k = 0;
                for e in fs::read_dir(&dir).map(|d| d.flatten().collect::<Vec<_>>()).unwrap_or_default() {
                    let n = e.file_name().to_string_lossy().into_owned();
                    if n == "titles.dat" || k >= max {
                        continue;
                    }
                    let x = out + 80 * k;
                    p.mem.w32(x, 0x21FF);
                    p.mem.slice(x + 4, 60).fill(0);
                    p.mem.w64(x + 8, e.metadata().map(|m| m.len()).unwrap_or(0));
                    p.mem.write_str(x + 64, &n, 16);
                    k += 1;
                }
                p.mem.w32(l + 4, k);
                p.mem.w32(l + 8, 0);
                p.mem.w32(l + 12, 0);
            }
            0
        }
        13 | 14 | 17 | 18 => {
            if matches!(mode, 17 | 18) && !dir.is_dir() {
                return 0x8011_0327;
            }
            store(p)
        }
        15 | 16 => {
            if !dir.is_dir() {
                return 0x8011_0327;
            }
            load(p, 0x8011_0329)
        }
        19 | 20 => {
            if !dir.is_dir() {
                return 0x8011_0327;
            }
            if fs::remove_file(dir.join(&file)).is_ok() {
                0
            } else {
                0x8011_0329
            }
        }
        22 => {
            let s = p.mem.r32(a + 0x5FC);
            if p.mem.valid(s) {
                for (off, v) in [(16, 0x8000u32), (20, 0x8000), (24, 0x10_0000)] {
                    p.mem.w32(s + off, v);
                }
            }
            if dir.is_dir() {
                0
            } else {
                0x8011_0327
            }
        }
        _ => 0,
    }
}
fn dir_size(d: &std::path::Path) -> u32 {
    fs::read_dir(d).map(|r| r.flatten().map(|e| e.metadata().map(|m| m.len().div_ceil(32768) * 32768).unwrap_or(0)).sum::<u64>()).unwrap_or(0) as u32
}
/// Motif avec « * » et « ? ».
fn wild(p: &str, s: &str) -> bool {
    fn go(p: &[u8], s: &[u8]) -> bool {
        match (p.first(), s.first()) {
            (None, None) => true,
            (Some(b'*'), _) => go(&p[1..], s) || (!s.is_empty() && go(p, &s[1..])),
            (Some(b'?'), Some(_)) => go(&p[1..], &s[1..]),
            (Some(a), Some(b)) if a == b => go(&p[1..], &s[1..]),
            _ => false,
        }
    }
    p.is_empty() || go(p.as_bytes(), s.as_bytes())
}

fn get_int(p: &mut Psp) {
    let (id, out) = (p.a(0), p.a(1));
    let v = match id {
        2 => 0,
        3 => 0,
        4 => 1,
        5 => 1,
        6 => 60,
        7 => 0,
        8 => p.k.lang,
        9 => 1,
        _ => return p.ret(0x8011_0103),
    };
    p.mem.w32(out, v);
    p.ret(0);
}
fn get_str(p: &mut Psp) {
    let (id, out, n) = (p.a(0), p.a(1), p.a(2));
    if id != 1 {
        return p.ret(0x8011_0103);
    }
    let s = "RomCloud";
    if n as usize <= s.len() {
        return p.ret(0x8011_0102);
    }
    p.mem.write(out, b"RomCloud\0");
    p.ret(0);
}
fn load_module(p: &mut Psp) {
    let id = p.a(0);
    if !(0x100..=0x601).contains(&id) {
        return p.ret(0x8011_1101);
    }
    if p.k.util.modules.contains(&id) {
        return p.ret(0x8011_1102);
    }
    p.k.util.modules.push(id);
    p.ret(0);
    p.busy(200);
}
fn unload_module(p: &mut Psp) {
    let id = p.a(0);
    let l = p.k.util.modules.len();
    p.k.util.modules.retain(|&m| m != id);
    p.ret(if p.k.util.modules.len() < l { 0 } else { 0x8011_1103 });
}
fn ok(p: &mut Psp) {
    p.ret(0);
}

macro_rules! dialog {
    ($k:expr) => {
        (|p: &mut Psp| init(p, $k), |p: &mut Psp| status(p, $k), |p: &mut Psp| update(p, $k), |p: &mut Psp| shutdown(p, $k))
    };
}
type D = (F, F, F, F);
const SAVE: D = dialog!(K_SAVE);
const MSG: D = dialog!(K_MSG);
const OSK: D = dialog!(K_OSK);
const NET: D = dialog!(K_NET);
const OTH: D = dialog!(K_OTHER);

pub const TABLE: &[(&str, F)] = &[
    ("sceUtilitySavedataInitStart", SAVE.0),
    ("sceUtilitySavedataGetStatus", SAVE.1),
    ("sceUtilitySavedataUpdate", SAVE.2),
    ("sceUtilitySavedataShutdownStart", SAVE.3),
    ("sceUtilityMsgDialogInitStart", MSG.0),
    ("sceUtilityMsgDialogGetStatus", MSG.1),
    ("sceUtilityMsgDialogUpdate", MSG.2),
    ("sceUtilityMsgDialogShutdownStart", MSG.3),
    ("sceUtilityMsgDialogAbort", MSG.3),
    ("sceUtilityOskInitStart", OSK.0),
    ("sceUtilityOskGetStatus", OSK.1),
    ("sceUtilityOskUpdate", OSK.2),
    ("sceUtilityOskShutdownStart", OSK.3),
    ("sceUtilityNetconfInitStart", NET.0),
    ("sceUtilityNetconfGetStatus", NET.1),
    ("sceUtilityNetconfUpdate", NET.2),
    ("sceUtilityNetconfShutdownStart", NET.3),
    ("sceUtilityGamedataInstallInitStart", OTH.0),
    ("sceUtilityGamedataInstallGetStatus", OTH.1),
    ("sceUtilityGamedataInstallUpdate", OTH.2),
    ("sceUtilityGamedataInstallShutdownStart", OTH.3),
    ("sceUtilityGetSystemParamInt", get_int),
    ("sceUtilityGetSystemParamString", get_str),
    ("sceUtilitySetSystemParamInt", ok),
    ("sceUtilitySetSystemParamString", ok),
    ("sceUtilityLoadModule", load_module),
    ("sceUtilityUnloadModule", unload_module),
    ("sceUtilityLoadNetModule", ok),
    ("sceUtilityUnloadNetModule", ok),
    ("sceUtilityLoadAvModule", ok),
    ("sceUtilityUnloadAvModule", ok),
    ("sceUtilityLoadUsbModule", ok),
    ("sceUtilityUnloadUsbModule", ok),
    ("sceUtilityCheckNetParam", |p| p.ret(0x8011_0601)),
    ("sceUtilityGetNetParam", |p| p.ret(0x8011_0601)),
];
