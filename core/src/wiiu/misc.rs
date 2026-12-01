//! Le reste du système : GamePad (vpad), télécommandes (padscore), ProcUI, sysapp, nn_*, réseau, IOS, zlib125, fenêtres.
use std::collections::BTreeMap;

use super::os::*;

/// Boutons de la machine (voir `Io::set_buttons`).
pub struct Io {
    pub buttons: u32,
    pub touch: Option<(u32, u32)>,
    sticks: [i32; 4],
    pub clicks: (bool, bool),
    /// Écrans montrés : 0 TV, 1 GamePad, 2 TV avec le GamePad en médaillon.
    pub view: u32,
    last_special: bool,
    held: u32,
    pub default_thread: [u32; 3],
    pub system_queue: u32,
    pub io_queue: u32,
    pub system_info: u32,
    pub save_path: u32,
    /// Police partagée : adresse, taille.
    pub font: (u32, u32),
    pub ints_off: [bool; 3],
    pub lc_used: [u32; 3],
    report_line: String,
    pub reports: Vec<String>,
    /// 0 normal, 1 sortie demandée, 2 premier plan rendu.
    pub exiting: u32,
    next_handle: u32,
    swkbd: (u32, u32),
    erreula: bool,
    zstreams: BTreeMap<u32, Z>,
}

/// Flux zlib : entrée accumulée, sortie décodée une fois complète.
struct Z {
    input: Vec<u8>,
    out: Vec<u8>,
    pos: usize,
    done: bool,
    bits: i32,
}

pub const TV_W: u32 = 1280;
pub const TV_H: u32 = 720;

impl Io {
    pub fn new() -> Io {
        Io { buttons: 0, touch: None, sticks: [0; 4], clicks: (false, false), view: std::env::var("WIIU_VIEW").ok().and_then(|v| v.parse().ok()).unwrap_or(0), last_special: false, held: 0, default_thread: [0; 3], system_queue: 0, io_queue: 0, system_info: 0, save_path: 0, font: (0, 0), ints_off: [false; 3], lc_used: [0; 3], report_line: String::new(), reports: Vec::new(), exiting: 0, next_handle: 0x100, swkbd: (0, 0), erreula: false, zstreams: BTreeMap::new() }
    }
    /// Masque de l'application : A 1, B 2, X 4, Y 8, Plus 16, Moins 32, haut 64, bas 128, gauche 256, droite 512, L 1024,
    /// R 2048, ZL 4096, ZR 8192, Home 16384. Bit 15 nul : bâtons en quartets signés (-7 à 7, y positif vers le bas),
    /// gauche x bits 16-19, y 20-23, droit x 24-27, y 28-31 ; la valeur -8 en x d'un bâton est son clic, en y du bâton
    /// droit elle change les écrans montrés. Bit 15 à 1 : stylet posé, x bits 16-23, y bits 24-31 (0 à 255 sur l'image) ;
    /// les bâtons gardent leur position.
    pub fn set_buttons(&mut self, b: u32) {
        self.buttons = b & 0x7FFF;
        if b >> 15 & 1 != 0 {
            let (x, y) = (b >> 16 & 255, b >> 24);
            self.touch = self.to_pad((x * 2 + 1) * TV_W / 512, (y * 2 + 1) * TV_H / 512);
            return;
        }
        self.touch = None;
        let n = |i: u32| (b >> (16 + 4 * i) & 15) as i32;
        let s = |v: i32| if v >= 8 { v - 16 } else { v };
        self.clicks = (n(0) == 8, n(2) == 8);
        for i in 0..4 {
            let v = s(n(i as u32));
            self.sticks[i] = if v == -8 { 0 } else { v };
        }
        let special = n(3) == 8;
        if special && !self.last_special {
            self.view = (self.view + 1) % 3;
        }
        self.last_special = special;
    }
    /// Point de l'image montrée → écran du GamePad (1280 × 720).
    fn to_pad(&self, x: u32, y: u32) -> Option<(u32, u32)> {
        if self.view != 2 {
            return Some((x, y));
        }
        // Médaillon en bas à droite (INSET_W × INSET_H).
        let (x0, y0) = (TV_W - super::INSET.0 - 16, TV_H - super::INSET.1 - 16);
        if x < x0 || y < y0 || x >= x0 + super::INSET.0 || y >= y0 + super::INSET.1 {
            return None;
        }
        Some(((x - x0) * TV_W / super::INSET.0, (y - y0) * TV_H / super::INSET.1))
    }
    pub fn report(&mut self, s: &str) {
        self.report_line += s;
        while let Some(i) = self.report_line.find('\n') {
            let l: String = self.report_line.drain(..=i).collect();
            if self.reports.len() < 400 {
                self.reports.push(l.trim_end().to_string());
            }
        }
    }
}

/// Objets du système créés au démarrage.
pub fn init(os: &mut Os) {
    for k in 0..2 {
        let q = os.sys_alloc(0x40, 16);
        let b = os.sys_alloc(16 * 64, 16);
        super::coreinit::init_queue(os, q, b, 64);
        if k == 0 {
            os.io.system_queue = q;
        } else {
            os.io.io_queue = q;
        }
    }
    let p = os.sys_alloc(0x20, 16);
    for (i, v) in [248_625_000u32, 1_243_125_000, (os.base_time >> 32) as u32, os.base_time as u32, 512 << 10, 2 << 20, 512 << 10, 5].into_iter().enumerate() {
        os.mem.w32(p + 4 * i as u32, v);
    }
    os.io.system_info = p;
    os.io.save_path = os.sys_alloc(0x600, 16);
    os.io.swkbd.1 = os.sys_alloc(0x800, 16);
}

fn stick(v: (i32, i32)) -> (f32, f32) {
    (v.0 as f32 / 7.0, -(v.1 as f32) / 7.0)
}

fn vpad_read(os: &mut Os) {
    let (p, n, err) = (os.a(1), os.a(2), os.a(3));
    if os.a(0) > 1 || n == 0 {
        if err != 0 {
            os.mem.w32(err, u32::MAX);
        }
        return os.ret(0);
    }
    if os.a(0) == 1 {
        // Second GamePad absent.
        if err != 0 {
            os.mem.w32(err, -2i32 as u32);
        }
        return os.ret(0);
    }
    const MAP: [u32; 15] = [0x8000, 0x4000, 0x2000, 0x1000, 8, 4, 0x200, 0x100, 0x800, 0x400, 0x20, 0x10, 0x80, 0x40, 2];
    let b = os.io.buttons;
    let mut h = 0;
    for (i, m) in MAP.iter().enumerate() {
        if b >> i & 1 != 0 {
            h |= m;
        }
    }
    if os.io.clicks.0 {
        h |= 0x40000;
    }
    if os.io.clicks.1 {
        h |= 0x20000;
    }
    let s = os.io.sticks;
    let (l, r) = (stick((s[0], s[1])), stick((s[2], s[3])));
    for (v, pos, neg) in [(l.0, 0x2000_0000, 0x4000_0000), (l.1, 0x1000_0000, 0x0800_0000), (r.0, 0x0200_0000, 0x0400_0000), (r.1, 0x0100_0000, 0x0080_0000)] {
        if v > 0.5 {
            h |= pos;
        } else if v < -0.5 {
            h |= neg;
        }
    }
    let old = os.io.held;
    os.io.held = h;
    os.mem.fill(p, 0, 0xAC);
    let m = &os.mem;
    m.w32(p, h);
    m.w32(p + 4, h & !old);
    m.w32(p + 8, old & !h);
    for (i, v) in [l.0, l.1, r.0, r.1].into_iter().enumerate() {
        m.wf(p + 0xC + 4 * i as u32, v);
    }
    // Au repos, à plat.
    m.wf(p + 0x20, -1.0);
    m.wf(p + 0x28, 1.0);
    m.wf(p + 0x34, 1.0);
    for i in 0..3 {
        m.wf(p + 0x6C + 16 * i, 1.0);
    }
    if let Some((x, y)) = os.io.touch {
        for o in [0x52, 0x5A, 0x62] {
            m.w16(p + o, (x * 4096 / TV_W) as u16);
            m.w16(p + o + 2, ((TV_H - 1 - y) * 4096 / TV_H) as u16);
            m.w16(p + o + 4, 1);
        }
    } else {
        for o in [0x52, 0x5A, 0x62] {
            m.w16(p + o + 6, 3);
        }
    }
    m.w8(p + 0xA0, 255);
    m.w8(p + 0xA1, 0xC0);
    m.w8(p + 0xA3, 255);
    if err != 0 {
        m.w32(err, 0);
    }
    os.ret(1)
}
/// Coordonnées brutes (0 à 4095, y vers le haut) → écran de w × h.
fn calibrated(os: &mut Os, out: u32, inp: u32, w: u32, h: u32) {
    let (x, y) = (os.mem.r16(inp) as u32, os.mem.r16(inp + 2) as u32);
    os.mem.w16(out, (x * w / 4096) as u16);
    os.mem.w16(out + 2, (h - 1 - (y * h / 4096).min(h - 1)) as u16);
    os.mem.w16(out + 4, os.mem.r16(inp + 4));
    os.mem.w16(out + 6, os.mem.r16(inp + 6));
}

fn request_exit(os: &mut Os) {
    if os.io.exiting == 0 {
        os.io.exiting = 1;
    }
    os.ret(0)
}
fn procui_messages(os: &mut Os) {
    let v = match os.io.exiting {
        0 => 0,
        1 => 2,
        _ => 3,
    };
    os.ret(v)
}

fn z_try(z: &mut Z) {
    let skip = if z.bits < 0 {
        0
    } else if z.input.starts_with(&[0x1F, 0x8B]) {
        let Some(&fl) = z.input.get(3) else { return };
        let mut o = 10;
        if fl & 4 != 0 {
            let Some(b) = z.input.get(o..o + 2) else { return };
            o += 2 + u16::from_le_bytes([b[0], b[1]]) as usize;
        }
        for k in [8, 16] {
            if fl & k != 0 {
                match z.input.get(o..).and_then(|s| s.iter().position(|&c| c == 0)) {
                    Some(n) => o += n + 1,
                    None => return,
                }
            }
        }
        o + if fl & 2 != 0 { 2 } else { 0 }
    } else {
        2
    };
    if z.input.len() <= skip {
        return;
    }
    let mut out = Vec::new();
    if crate::psp::disc::inflate(&z.input[skip..], &mut out, 1 << 28) {
        z.out = out;
        z.done = true;
    }
}
fn z_init(os: &mut Os, bits: i32) {
    let p = os.a(0);
    os.io.zstreams.insert(p, Z { input: Vec::new(), out: Vec::new(), pos: 0, done: false, bits });
    os.mem.w32(p + 8, 0);
    os.mem.w32(p + 20, 0);
    os.ret(0)
}
/// z_stream : next_in 0, avail_in 4, total_in 8, next_out 12, avail_out 16, total_out 20.
fn z_inflate(os: &mut Os) {
    let p = os.a(0);
    let g = |o: u32| os.mem.r32(p + o);
    let (ni, ai, ti, no, ao, to) = (g(0), g(4), g(8), g(12), g(16), g(20));
    let Some(z) = os.io.zstreams.get_mut(&p) else { return os.ret(-2i32 as u32) };
    if !z.done && ai > 0 {
        z.input.extend_from_slice(os.mem.bytes(ni, ai));
        z_try(z);
        os.mem.w32(p, ni + ai);
        os.mem.w32(p + 4, 0);
        os.mem.w32(p + 8, ti + ai);
    }
    let n = (z.out.len() - z.pos).min(ao as usize);
    os.mem.put(no, &z.out[z.pos..z.pos + n]);
    z.pos += n;
    let end = z.done && z.pos == z.out.len();
    os.mem.w32(p + 12, no + n as u32);
    os.mem.w32(p + 16, ao - n as u32);
    os.mem.w32(p + 20, to + n as u32);
    os.ret(if end { 1 } else if ai == 0 && n == 0 { -5i32 as u32 } else { 0 })
}
fn uncompress(os: &mut Os) {
    let (d, pn, s, n) = (os.a(0), os.a(1), os.a(2), os.a(3));
    let mut z = Z { input: os.mem.bytes(s, n).to_vec(), out: Vec::new(), pos: 0, done: false, bits: 15 };
    z_try(&mut z);
    if !z.done {
        return os.ret(-3i32 as u32);
    }
    if z.out.len() as u32 > os.mem.r32(pn) {
        return os.ret(-5i32 as u32);
    }
    os.mem.put(d, &z.out);
    os.mem.w32(pn, z.out.len() as u32);
    os.ret(0)
}

fn ucs2(os: &Os, p: u32, s: &str, max: u32) {
    let mut i = 0;
    for u in s.encode_utf16().take(max as usize - 1) {
        os.mem.w16(p + 2 * i, u);
        i += 1;
    }
    os.mem.w16(p + 2 * i, 0);
}

/// Configuration du système lue par nom : (nom 64 octets, accès, type, erreur, taille, données) par entrée de 0x54.
fn uc_read(os: &mut Os) {
    let (n, p) = (os.a(1), os.a(2));
    for i in 0..n.min(64) {
        let e = p + 0x54 * i;
        let name = os.mem.str(e);
        let (ty, size, data) = (os.mem.r32(e + 0x44), os.mem.r32(e + 0x4C), os.mem.r32(e + 0x50));
        // Langue 2 (français), pays 77 (France) ; le reste nul.
        let v = match name.as_str() {
            "cafe.language" => 2,
            "cafe.cntry_reg" => 77,
            _ => 0,
        };
        os.mem.w32(e + 0x48, 0);
        if data != 0 {
            os.mem.fill(data, 0, size.min(256));
            match (ty, size) {
                (1, _) | (_, 1) => os.mem.w8(data, v as u8),
                (2, _) | (_, 2) => os.mem.w16(data, v as u16),
                (3, _) => os.mem.w32(data, v),
                _ => {}
            }
        }
    }
    os.ret(0)
}

const ZERO: Hle = |os| os.ret(0);
const ONE: Hle = |os| os.ret(1);
const NOP: Hle = |_| {};
const FAIL: Hle = |os| os.ret(u32::MAX);
const IOS_FAIL: Hle = |os| os.ret(-0x1Ei32 as u32);
const HANDLE: Hle = |os| {
    os.io.next_handle += 1;
    let h = os.io.next_handle;
    os.ret(h)
};
/// Bibliothèque de fenêtres : taille de travail.
const WORK: Hle = |os| os.ret(0x10_0000);

pub const TABLE: &[(&str, &str, Hle)] = &[
    // GamePad
    ("vpad", "VPADInit", NOP),
    ("vpad", "VPADShutdown", NOP),
    ("vpad", "VPADRead", vpad_read),
    ("vpad", "VPADGetTPCalibratedPoint", |os| {
        let (o, i) = (os.a(1), os.a(2));
        calibrated(os, o, i, 1280, 720)
    }),
    ("vpad", "VPADGetTPCalibratedPointEx", |os| {
        let (r, o, i) = (os.a(1), os.a(2), os.a(3));
        let (w, h) = [(1920, 1080), (1280, 720), (854, 480)][(r as usize).min(2)];
        calibrated(os, o, i, w, h)
    }),
    ("vpad", "VPADGetTPCalibrationParam", |os| {
        let p = os.a(1);
        os.mem.w32(p, 0);
        os.mem.wf(p + 4, 1280.0 / 4096.0);
        os.mem.wf(p + 8, 720.0 / 4096.0)
    }),
    ("vpad", "VPADSetTPCalibrationParam", NOP),
    ("vpad", "VPADSetAccParam", NOP),
    ("vpad", "VPADSetBtnRepeat", NOP),
    ("vpad", "VPADSetSensorBar", NOP),
    ("vpad", "VPADSetSamplingCallback", ZERO),
    ("vpad", "VPADControlMotor", ZERO),
    ("vpad", "VPADStopMotor", NOP),
    ("vpad", "VPADGetLcdMode", |os| {
        os.mem.w32(os.a(1), 1);
        os.ret(0)
    }),
    ("vpad", "VPADSetLcdMode", ZERO),
    ("vpadbase", "VPADBASEGetState", ONE),
    ("vpadbase", "VPADBASEInit", NOP),
    // Télécommandes : aucune
    ("padscore", "KPADInit", NOP),
    ("padscore", "KPADInitEx", NOP),
    ("padscore", "KPADShutdown", NOP),
    ("padscore", "KPADRead", ZERO),
    ("padscore", "KPADReadEx", |os| {
        let e = os.a(3);
        if e != 0 {
            os.mem.w32(e, -2i32 as u32);
        }
        os.ret(0)
    }),
    ("padscore", "KPADSetConnectCallback", ZERO),
    ("padscore", "KPADGetMaxControllers", |os| os.ret(4)),
    ("padscore", "KPADSetMaxControllers", ZERO),
    ("padscore", "WPADInit", NOP),
    ("padscore", "WPADGetStatus", |os| os.ret(3)),
    ("padscore", "WPADProbe", |os| {
        let p = os.a(1);
        if p != 0 {
            os.mem.w32(p, 253);
        }
        os.ret(u32::MAX)
    }),
    ("padscore", "WPADEnableURCC", NOP),
    ("padscore", "WPADEnableWiiRemote", NOP),
    ("padscore", "WPADSetConnectCallback", ZERO),
    ("padscore", "WPADSetExtensionCallback", ZERO),
    ("padscore", "WPADSetDataFormat", FAIL),
    ("padscore", "WPADControlMotor", NOP),
    ("padscore", "WPADDisconnect", NOP),
    ("padscore", "WPADIsMotorEnabled", ZERO),
    // ProcUI
    ("proc_ui", "ProcUIInit", NOP),
    ("proc_ui", "ProcUIInitEx", NOP),
    ("proc_ui", "ProcUIShutdown", NOP),
    ("proc_ui", "ProcUIProcessMessages", procui_messages),
    ("proc_ui", "ProcUISubProcessMessages", procui_messages),
    ("proc_ui", "ProcUIIsRunning", ONE),
    ("proc_ui", "ProcUIInForeground", ONE),
    ("proc_ui", "ProcUIInShutdown", |os| {
        let v = os.io.exiting >= 2;
        os.ret(v as u32)
    }),
    ("proc_ui", "ProcUIDrawDoneRelease", |os| os.io.exiting = 2),
    ("proc_ui", "ProcUIRegisterCallback", NOP),
    ("proc_ui", "ProcUIRegisterCallbackCore", NOP),
    ("proc_ui", "ProcUIRegisterBackgroundCallback", NOP),
    ("proc_ui", "ProcUIClearCallbacks", NOP),
    ("proc_ui", "ProcUISetSaveCallback", NOP),
    ("proc_ui", "ProcUISetCallbackStackSize", NOP),
    ("proc_ui", "ProcUICalcMemorySize", ZERO),
    ("proc_ui", "ProcUISetMemoryPool", ZERO),
    ("proc_ui", "ProcUISetMEM1Storage", ZERO),
    ("proc_ui", "ProcUISetBucketStorage", ZERO),
    ("coreinit", "OSEnableHomeButtonMenu", ONE),
    ("coreinit", "OSIsHomeButtonMenuEnabled", ONE),
    ("coreinit", "OSEnableForegroundExit", NOP),
    ("coreinit", "OSReleaseForeground", NOP),
    ("coreinit", "OSSavesDone_ReadyToRelease", NOP),
    ("coreinit", "OSBlockThreadsOnExit", NOP),
    ("coreinit", "OSShutdown", request_exit),
    ("coreinit", "OSRequestFastExit", request_exit),
    ("coreinit", "OSGetTitleID", |os| {
        let v = os.fs.title_id();
        os.ret64(v)
    }),
    ("coreinit", "OSGetOSID", |os| os.ret64(0x0005_0010_1000_400A)),
    ("coreinit", "OSGetUPID", |os| os.ret(2)),
    ("coreinit", "OSGetPFID", |os| os.ret(15)),
    ("coreinit", "__OSGetProcessSDKVersion", |os| os.ret(21204)),
    ("coreinit", "OSLaunchTitlel", request_exit),
    ("coreinit", "OSLaunchTitlev", request_exit),
    ("coreinit", "OSGetArgcArgv", |os| {
        os.mem.w32(os.a(0), 0);
        os.mem.w32(os.a(1), 0)
    }),
    ("sysapp", "SYSLaunchMenu", request_exit),
    ("sysapp", "SYSLaunchTitle", request_exit),
    ("sysapp", "SYSRelaunchTitle", request_exit),
    ("sysapp", "_SYSLaunchTitleWithStdArgsInNoSplash", request_exit),
    ("sysapp", "SYSCheckTitleExists", ZERO),
    ("sysapp", "SYSGetStandardResult", ZERO),
    ("sysapp", "_SYSGetSystemApplicationTitleId", |os| os.ret64(0)),
    // IOS, MCP, configuration
    ("coreinit", "IOS_Open", IOS_FAIL),
    ("coreinit", "IOS_OpenAsync", IOS_FAIL),
    ("coreinit", "IOS_Close", ZERO),
    ("coreinit", "IOS_Ioctl", IOS_FAIL),
    ("coreinit", "IOS_IoctlAsync", IOS_FAIL),
    ("coreinit", "IOS_Ioctlv", IOS_FAIL),
    ("coreinit", "IOS_IoctlvAsync", IOS_FAIL),
    ("coreinit", "MCP_Open", HANDLE),
    ("coreinit", "MCP_Close", ZERO),
    ("coreinit", "MCP_GetSystemVersion", |os| {
        let p = os.a(1);
        for (i, v) in [5, 5, 6].into_iter().enumerate() {
            os.mem.w32(p + 4 * i as u32, v);
        }
        os.mem.w8(p + 12, b'E');
        os.ret(0)
    }),
    ("coreinit", "MCP_GetSysProdSettings", |os| {
        let p = os.a(1);
        os.mem.fill(p, 0, 0x46);
        // Région : Europe.
        os.mem.w32(p, 4);
        os.mem.w32(p + 8, 4);
        os.ret(0)
    }),
    ("coreinit", "MCP_GetOwnTitleInfo", FAIL),
    ("coreinit", "MCP_TitleCount", ZERO),
    ("coreinit", "IM_Open", HANDLE),
    ("coreinit", "IM_Close", ZERO),
    ("coreinit", "IM_GetEventNotify", ZERO),
    ("coreinit", "IM_CancelGetEventNotify", ZERO),
    ("coreinit", "IM_SetDeviceState", ZERO),
    ("coreinit", "IM_GetHomeButtonParams", ZERO),
    ("coreinit", "IM_EnableDim", ZERO),
    ("coreinit", "IM_DisableDim", ZERO),
    ("coreinit", "IM_EnableAPD", ZERO),
    ("coreinit", "IM_DisableAPD", ZERO),
    ("coreinit", "UCOpen", HANDLE),
    ("coreinit", "UCClose", ZERO),
    ("coreinit", "UCReadSysConfig", uc_read),
    ("coreinit", "UCWriteSysConfig", ZERO),
    ("coreinit", "bspInitializeShimInterface", ZERO),
    ("coreinit", "bspGetHardwareVersion", |os| {
        os.mem.w32(os.a(0), 0x2111_0000 | 0x70);
        os.ret(0)
    }),
    ("coreinit", "bspRead", FAIL),
    ("coreinit", "OSDriver_Register", ZERO),
    ("coreinit", "OSDriver_Deregister", ZERO),
    ("coreinit", "OSDriver_CopyFromSaveArea", ZERO),
    ("coreinit", "OSDriver_CopyToSaveArea", ZERO),
    // Copies par DMA : immédiates
    ("dmae", "DMAECopyMem", |os| {
        let (d, s, n, sw) = (os.a(0), os.a(1), os.a(2), os.a(3));
        match sw {
            0 => os.mem.copy(d, s, 4 * n),
            1 => {
                for i in 0..2 * n {
                    os.mem.w16(d + 2 * i, os.mem.r16(s + 2 * i).swap_bytes());
                }
            }
            _ => {
                for i in 0..n {
                    os.mem.w32(d + 4 * i, os.mem.r32(s + 4 * i).swap_bytes());
                }
            }
        }
        os.ret64(1)
    }),
    ("dmae", "DMAEFillMem", |os| {
        let (d, v, n) = (os.a(0), os.a(1), os.a(2));
        for i in 0..n {
            os.mem.w32(d + 4 * i, v);
        }
        os.ret64(1)
    }),
    ("dmae", "DMAEWaitDone", ONE),
    ("dmae", "DMAEGetRetiredTimeStamp", |os| os.ret64(1)),
    ("dmae", "DMAEGetLastSubmittedTimeStamp", |os| os.ret64(1)),
    ("dmae", "DMAESetTimeout", NOP),
    ("dmae", "DMAEGetTimeout", ZERO),
    ("dmae", "DMAESemaphore", |os| os.ret64(1)),
    // Réseau : absent
    ("nsysnet", "socket_lib_init", ZERO),
    ("nsysnet", "socket_lib_finish", ZERO),
    ("nsysnet", "socketlasterr", |os| os.ret(50)),
    ("nsysnet", "socket", FAIL),
    ("nsysnet", "accept", FAIL),
    ("nsysnet", "bind", FAIL),
    ("nsysnet", "connect", FAIL),
    ("nsysnet", "listen", FAIL),
    ("nsysnet", "recv", FAIL),
    ("nsysnet", "recvfrom", FAIL),
    ("nsysnet", "send", FAIL),
    ("nsysnet", "sendto", FAIL),
    ("nsysnet", "select", ZERO),
    ("nsysnet", "shutdown", FAIL),
    ("nsysnet", "socketclose", ZERO),
    ("nsysnet", "setsockopt", FAIL),
    ("nsysnet", "getsockopt", FAIL),
    ("nsysnet", "getaddrinfo", |os| os.ret(0xFE)),
    ("nsysnet", "freeaddrinfo", NOP),
    ("nsysnet", "gethostbyname", ZERO),
    ("nsysnet", "htonl", |os| {
        let v = os.a(0);
        os.ret(v)
    }),
    ("nsysnet", "htons", |os| {
        let v = os.a(0) & 0xFFFF;
        os.ret(v)
    }),
    ("nsysnet", "ntohl", |os| {
        let v = os.a(0);
        os.ret(v)
    }),
    ("nsysnet", "ntohs", |os| {
        let v = os.a(0) & 0xFFFF;
        os.ret(v)
    }),
    ("nsysnet", "inet_aton", |os| {
        let s = os.mem.str(os.a(0));
        let v: Vec<u8> = s.split('.').filter_map(|x| x.parse().ok()).collect();
        if v.len() != 4 {
            return os.ret(0);
        }
        os.mem.put(os.a(1), &v);
        os.ret(1)
    }),
    ("nsysnet", "inet_pton", ZERO),
    ("nsysnet", "inet_ntop", ZERO),
    ("nn_ac", "ACInitialize", ZERO),
    ("nn_ac", "ACFinalize", NOP),
    ("nn_ac", "ACConnect", FAIL),
    ("nn_ac", "ACConnectAsync", FAIL),
    ("nn_ac", "ACClose", ZERO),
    ("nn_ac", "ACGetAssignedAddress", |os| {
        os.mem.w32(os.a(0), 0);
        os.ret(u32::MAX)
    }),
    ("nn_ac", "Initialize__Q2_2nn2acFv", ZERO),
    ("nn_ac", "Finalize__Q2_2nn2acFv", NOP),
    ("nn_ac", "Connect__Q2_2nn2acFv", FAIL),
    ("nn_ac", "ConnectAsync__Q2_2nn2acFv", FAIL),
    ("nn_ac", "IsApplicationConnected__Q2_2nn2acFPb", |os| {
        os.mem.w8(os.a(0), 0);
        os.ret(0)
    }),
    // Compte : un seul, local
    ("nn_act", "Initialize__Q2_2nn3actFv", ZERO),
    ("nn_act", "Finalize__Q2_2nn3actFv", ZERO),
    ("nn_act", "GetSlotNo__Q2_2nn3actFv", ONE),
    ("nn_act", "GetSlotNo", ONE),
    ("nn_act", "GetDefaultAccount__Q2_2nn3actFv", ONE),
    ("nn_act", "GetParentalControlSlotNo__Q2_2nn3actFv", ONE),
    ("nn_act", "GetNumOfAccounts__Q2_2nn3actFv", ONE),
    ("nn_act", "GetActiveAccountsCount__Q2_2nn3actFv", ONE),
    ("nn_act", "IsSlotOccupied__Q2_2nn3actFUc", |os| {
        let v = os.a(0) & 0xFF;
        os.ret((v == 1 || v == 254) as u32)
    }),
    ("nn_act", "IsNetworkAccount__Q2_2nn3actFv", ZERO),
    ("nn_act", "IsNetworkAccountEx__Q2_2nn3actFUc", ZERO),
    ("nn_act", "GetPersistentId__Q2_2nn3actFv", |os| os.ret(0x8000_0001)),
    ("nn_act", "GetPersistentIdEx__Q2_2nn3actFUc", |os| os.ret(0x8000_0001)),
    ("nn_act", "GetPrincipalId__Q2_2nn3actFv", ZERO),
    ("nn_act", "GetAccountId__Q2_2nn3actFPc", |os| {
        os.mem.w8(os.a(0), 0);
        os.ret(0)
    }),
    ("nn_act", "GetMiiName__Q2_2nn3actFPw", |os| {
        ucs2(os, os.a(0), "Joueur", 11);
        os.ret(0)
    }),
    ("nn_act", "GetMii__Q2_2nn3actFP12FFLStoreData", |os| {
        os.mem.fill(os.a(0), 0, 0x60);
        os.ret(0)
    }),
    ("nn_act", "GetUuid__Q2_2nn3actFP7ACTUuid", |os| {
        os.mem.fill(os.a(0), 0x11, 16);
        os.ret(0)
    }),
    ("nn_act", "GetSimpleAddressId__Q2_2nn3actFPUi", |os| {
        os.mem.w32(os.a(0), 0x4D00_0000);
        os.ret(0)
    }),
    ("nn_act", "GetCountry__Q2_2nn3actFPc", |os| {
        os.mem.put(os.a(0), b"FR\0");
        os.ret(0)
    }),
    // Amis : hors ligne, liste vide
    ("nn_fp", "Initialize__Q2_2nn2fpFv", ZERO),
    ("nn_fp", "Finalize__Q2_2nn2fpFv", ZERO),
    ("nn_fp", "IsInitialized__Q2_2nn2fpFv", ONE),
    ("nn_fp", "IsOnline__Q2_2nn2fpFv", ZERO),
    ("nn_fp", "GetMyPrincipalId__Q2_2nn2fpFv", ZERO),
    ("nn_fp", "GetMyAccountId__Q2_2nn2fpFPc", |os| {
        os.mem.w8(os.a(0), 0);
        os.ret(0)
    }),
    ("nn_fp", "LoginAsync__Q2_2nn2fpFPFQ2_2nn6ResultPv_vPv", FAIL),
    ("nn_fp", "IsJoinable__Q2_2nn2fpFPCQ3_2nn2fp8GameModeUL", ZERO),
    // Miiverse : indisponible
    ("nn_olv", "Initialize__Q2_2nn3olvFPCQ3_2nn3olv15InitializeParam", FAIL),
    ("nn_olv", "Finalize__Q2_2nn3olvFv", ZERO),
    ("nn_olv", "IsInitialized__Q2_2nn3olvFv", ZERO),
    ("nn_aoc", "AOC_Initialize", ZERO),
    ("nn_aoc", "AOC_ListTitle", |os| {
        os.mem.w32(os.a(0), 0);
        os.ret(0)
    }),
    ("nn_aoc", "AOC_CalculateWorkBufferSize", |os| os.ret(0x1000)),
    ("nn_ccr", "CCRSysInit", ZERO),
    ("nn_ccr", "CCRSysExit", NOP),
    ("nn_ccr", "CCRSysGetPairingState", ZERO),
    ("nn_ccr", "CCRSysStartPairing", FAIL),
    ("nsysccr", "CCRCDCSysSetDrcState", ZERO),
    ("nsysccr", "CCRCDCSetMultiDrc", ZERO),
    ("nsyskbd", "KBDSetup", ZERO),
    ("nsyskbd", "KBDTeardown", ZERO),
    ("nsyshid", "HIDSetup", ZERO),
    ("nsyshid", "HIDAddClient", ZERO),
    ("nfc", "NFCInit", FAIL),
    ("mic", "MICInit", FAIL),
    ("camera", "CAMInit", ZERO),
    // Fenêtre d'erreur : confirmée dès qu'elle paraît
    ("erreula", "ErrEulaCreate__3RplFPUcQ3_2nn7erreula10RegionTypeQ3_2nn7erreula8LangTypeP8FSClient", ONE),
    ("erreula", "ErrEulaDestroy__3RplFv", NOP),
    ("erreula", "ErrEulaAppearError__3RplFRCQ3_2nn7erreula9AppearArg", |os| {
        os.io.erreula = true;
        os.ret(1)
    }),
    ("erreula", "ErrEulaDisappearError__3RplFv", |os| {
        os.io.erreula = false;
        os.ret(1)
    }),
    ("erreula", "ErrEulaGetStateErrorViewer__3RplFv", |os| {
        let v = os.io.erreula;
        os.ret(if v { 2 } else { 0 })
    }),
    ("erreula", "ErrEulaIsDecideSelectButtonError__3RplFv", |os| {
        let v = os.io.erreula;
        os.ret(v as u32)
    }),
    ("erreula", "ErrEulaIsDecideSelectLeftButtonError__3RplFv", |os| {
        let v = os.io.erreula;
        os.ret(v as u32)
    }),
    ("erreula", "ErrEulaIsDecideSelectRightButtonError__3RplFv", ZERO),
    ("erreula", "ErrEulaCalc__3RplFRCQ3_2nn7erreula14ControllerInfo", NOP),
    ("erreula", "ErrEulaDrawTV__3RplFv", NOP),
    ("erreula", "ErrEulaDrawDRC__3RplFv", NOP),
    ("erreula", "ErrEulaGetResultType__3RplFv", ZERO),
    // Clavier : rend le texte déjà présent
    ("swkbd", "SwkbdGetWorkMemorySize__3RplFUi", WORK),
    ("swkbd", "SwkbdCreate__3RplFPUcQ3_2nn5swkbd10RegionTypeUiP8FSClient", ONE),
    ("swkbd", "SwkbdDestroy__3RplFv", NOP),
    ("swkbd", "SwkbdAppearInputForm__3RplFRCQ3_2nn5swkbd9AppearArg", |os| {
        os.io.swkbd.0 = 2;
        if os.mem.r16(os.io.swkbd.1) == 0 {
            ucs2(os, os.io.swkbd.1, "Joueur", 64);
        }
        os.ret(1)
    }),
    ("swkbd", "SwkbdDisappearInputForm__3RplFv", |os| {
        os.io.swkbd.0 = 0;
        os.ret(1)
    }),
    ("swkbd", "SwkbdAppearKeyboard__3RplFRCQ3_2nn5swkbd11KeyboardArg", ONE),
    ("swkbd", "SwkbdDisappearKeyboard__3RplFv", ONE),
    ("swkbd", "SwkbdGetStateInputForm__3RplFv", |os| {
        let v = os.io.swkbd.0;
        os.ret(v)
    }),
    ("swkbd", "SwkbdGetStateKeyboard__3RplFv", ZERO),
    ("swkbd", "SwkbdIsDecideOkButton__3RplFPb", |os| {
        let p = os.a(0);
        if p != 0 {
            os.mem.w8(p, 0);
        }
        let v = os.io.swkbd.0 == 2;
        os.ret(v as u32)
    }),
    ("swkbd", "SwkbdIsDecideCancelButton__3RplFPb", ZERO),
    ("swkbd", "SwkbdGetInputFormString__3RplFv", |os| {
        let p = os.io.swkbd.1;
        os.ret(p)
    }),
    ("swkbd", "SwkbdSetInputFormString__3RplFPCw", |os| {
        let (p, q) = (os.a(0), os.io.swkbd.1);
        for i in 0..512 {
            let c = os.mem.r16(p + 2 * i);
            os.mem.w16(q + 2 * i, c);
            if c == 0 {
                break;
            }
        }
    }),
    ("swkbd", "SwkbdCalc__3RplFRCQ3_2nn5swkbd14ControllerInfo", NOP),
    ("swkbd", "SwkbdDrawTV__3RplFv", NOP),
    ("swkbd", "SwkbdDrawDRC__3RplFv", NOP),
    ("swkbd", "SwkbdIsNeedCalcSubThreadFont__3RplFv", ZERO),
    ("swkbd", "SwkbdIsNeedCalcSubThreadPredict__3RplFv", ZERO),
    // zlib
    ("zlib125", "inflateInit_", |os| z_init(os, 15)),
    ("zlib125", "inflateInit2_", |os| {
        let b = os.a(1) as i32;
        z_init(os, b)
    }),
    ("zlib125", "inflate", z_inflate),
    ("zlib125", "inflateReset", |os| {
        let b = os.io.zstreams.get(&os.a(0)).map_or(15, |z| z.bits);
        z_init(os, b)
    }),
    ("zlib125", "inflateEnd", |os| {
        let p = os.a(0);
        os.io.zstreams.remove(&p);
        os.ret(0)
    }),
    ("zlib125", "uncompress", uncompress),
    ("zlib125", "zlibVersion", |os| {
        let s = os.sys_str("1.2.5");
        os.ret(s)
    }),
    ("zlib125", "crc32", |os| {
        let (c, p, n) = (os.a(0), os.a(1), os.a(2));
        let mut r = !c;
        for &b in os.mem.bytes(p, n).iter() {
            r ^= b as u32;
            for _ in 0..8 {
                r = if r & 1 != 0 { 0xEDB8_8320 ^ (r >> 1) } else { r >> 1 };
            }
        }
        os.ret(if p == 0 { 0 } else { !r })
    }),
    ("zlib125", "adler32", |os| {
        let (c, p, n) = (os.a(0), os.a(1), os.a(2));
        let (mut a, mut b) = (c & 0xFFFF, c >> 16);
        for &x in os.mem.bytes(p, n).iter() {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        os.ret(if p == 0 { 1 } else { b << 16 | a })
    }),
];
