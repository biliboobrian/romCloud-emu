//! Nintendo 64 (en cours) : processeur VR4300, bus, démarrage refait en Rust, image (VI), son (AI).
//!
//! Étape 1 : le processeur passe par son interpréteur de référence, uniquement dans l'outil en ligne de
//! commande (le système n'est pas encore proposé dans l'application) ; viendront ensuite le recompilateur
//! du VR4300 (vérifié contre l'interpréteur), celui du RSP, et le RDP.
mod ahead;
pub mod bus;
pub mod gfx_lights;
pub mod recomp;
pub mod rdp;
pub mod rdp_gpu;
pub mod rsp;
pub mod rsp_recomp;
pub mod vr4300;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::jit::{BlockFn, Jit};

use crate::system::{Machine, SystemInfo};
use bus::{N64Bus, MI_SP};
use rdp::Rdp;
use rsp::Rsp;
use vr4300::Vr4300;

const CPU_HZ: f64 = 93_750_000.0;
/// Bloc d'attente : le reste de la tranche passe d'un coup.
const IDLE: u32 = u32::MAX;

#[repr(C)]
pub struct N64 {
    pub cpu: Vr4300,
    pub bus: N64Bus,
    pub rsp: Rsp,
    pub rdp: Rdp,
    /// RDP sur un autre cœur (None : dessin sur place, essais).
    rdp_worker: Option<RdpWorker>,
    /// Processeur graphique qui dessine (None : indisponible, avec la raison).
    gpu: Option<GpuShared>,
    /// Affichage sur le processeur graphique (demandé par l'application) : images jamais relues.
    view: Option<std::sync::Arc<crate::gpu_view::GpuView>>,
    gpu_error: Option<String>,
    /// Code traduit (None : interpréteur de référence, essais seulement).
    pub jit: Option<Jit>,
    /// Blocs de chaque page de 4 Ko de RDRAM (oubliés quand la page est réécrite).
    page_blocks: HashMap<u32, Vec<u32>>,
    /// Blocs directs en RDRAM : clé → (fonction, longueur en octets, empreinte du code).
    block_info: HashMap<u32, (BlockFn, u32, u64)>,
    /// Blocs oubliés (code réécrit), gardés par clé : repris sans retraduction si le code revient
    /// identique (données voisines écrites, module rechargé).
    retired: HashMap<u32, Vec<(BlockFn, u32, u64)>>,
    /// Code traduit à garder dans le dossier du jeu (repris d'une partie à l'autre d'après son contenu) :
    /// VR4300 (clé, longueur, empreinte, code), RSP (adresse, mots lus, code) ; nouveaux depuis l'écriture.
    code_kept: CodeKept,
    code_unsaved: bool,
    /// Premier et dernier blocs traduits pas encore écrits : le fichier du code est aussi écrit pendant la
    /// partie (3 s sans bloc nouveau, 30 s au plus) ; un arrêt brutal le perdait.
    code_new_at: Option<(std::time::Instant, std::time::Instant)>,
    /// Blocs traduits sous le TLB : (adresse virtuelle, physique) → fonction, et l'inverse par clé.
    /// Blocs des adresses traduites par le TLB : (PC, adresse physique | mode FPU, adresse physique du
    /// créneau d'un saut en fin de page ou 0).
    tlb_blocks: HashMap<(u32, u32, u32), BlockFn>,
    /// Blocs du RSP par adresse, avec les mots de code qu'ils couvrent.
    rsp_by_code: HashMap<u32, Vec<(Vec<u32>, BlockFn)>>,
    tlb_keys: HashMap<u32, (u32, u32, u32)>,
    /// Cache direct des blocs des segments directs : (PC, mode FR, fonction) par adresse.
    fast_blocks: Vec<(u32, bool, usize)>,
    /// Même table pour les blocs trouvés par le TLB, valables pour une génération du TLB.
    fast_tlb: Vec<(u32, bool, usize, u32)>,
    /// Blocs du TLB connus par leur contenu (PC, adresse physique | mode, créneau) → (fonction, longueur,
    /// empreinte, mot du créneau) : repris sans retraduction (même partie ou partie précédente).
    tlb_retired: HashMap<(u32, u32, u32), Vec<(BlockFn, u32, u64, u32)>>,
    /// Cache direct des blocs du RSP pour le microcode courant : fonction par adresse (0 : vide).
    fast_rsp: Vec<usize>,
    /// Blocs qui sont des boucles d'attente (adresse de la fonction).
    idle_blocks: std::collections::HashSet<usize>,
    next_tlb_key: u32,
    /// Blocs du RSP : (empreinte de la mémoire de code, adresse) → fonction.
    rsp_blocks: HashMap<(u64, u32), BlockFn>,
    imem_hash: u64,
    next_rsp_key: u32,
    /// Entrée des blocs du RSP depuis Rust (convention C → convention des blocs), traduite au début.
    rsp_entry: Option<unsafe extern "C" fn(*mut u8, usize) -> u32>,
    pub rsp_blocks_run: u64,
    pub blocks_run: u64,
    /// Essais : chaque bloc est refait par l'interpréteur de référence et comparé.
    pub verify: bool,
    pub mismatches: u64,
    verify_log: Vec<String>,
    pub rsp_instructions: u64,
    /// Temps passé (mise au point) : RSP, RDP.
    t_rsp: std::time::Duration,
    t_rdp: std::time::Duration,
    /// Dernier marqueur d'écritures en RDRAM envoyé au RDP.
    rdp_epoch_sent: u64,
    t_total: std::time::Duration,
    pub rdp_commands: u64,
    pub dir: Option<PathBuf>,
    pub cic: u32,
    pub instructions: u64,
    pub rsp_tasks: u64,
    frame: Vec<u32>,
    width: u32,
    height: u32,
    audio: Vec<i16>,
    /// Échantillons du tampon AI en cours déjà joués.
    ai_pos: f64,
    audio_frac: f64,
    history: Vec<(u32, u32, u32, u32)>,
    dumped: bool,
    frames: u64,
    /// Mise au point (variables d'environnement lues au démarrage) : historique, appel surveillé,
    /// interruptions, tâches du RSP.
    dbg_hist: bool,
    dbg_watch: Option<u32>,
    dbg_int: bool,
    dbg_task: bool,
    /// Lumières de la tâche graphique en cours (relief des textures), voir gfx_lights.
    gfx_track: Option<gfx_lights::Track>,
    pub gfx_lights: bool,
    /// Relief coupé : le RDP doit oublier sa lumière (marqueur à la prochaine liste).
    gfx_off_pending: bool,
    /// Lissage des images 2D à transmettre au RDP (marqueur à la prochaine liste).
    smooth_2d_pending: Option<u8>,
    gfx_stats: [u64; 6],
    dbg_no_fast: bool,
    /// Essais : RSP sur l'interpréteur de référence (N64_RSP_INTERP).
    dbg_rsp_interp: bool,
    /// Essais : chaque bloc du RSP comparé à l'interpréteur (N64_VERIFY_RSP).
    dbg_verify_rsp: bool,
    dbg_prof: bool,
    t_blocks: std::time::Duration,
    t_rsp_blocks: std::time::Duration,
    real_instructions: u64,
    /// Profil (N64_PROF) : par PC de début de bloc, (exécutions, cycles).
    prof_hist: HashMap<u32, (u64, u64)>,
    /// Traductions du VR4300 : temps et nombre.
    t_compile: std::time::Duration,
    compiled: u64,
    reused: u64,
    /// Blocs traduits d'avance par d'autres fils (N64_AHEAD=0 : non).
    ahead: Option<ahead::Ahead>,
}

/// Remet la cartouche dans l'ordre des octets de la console (.z64) depuis .v64 (octets échangés) ou .n64
/// (mots inversés).
fn normalize(mut rom: Vec<u8>) -> Vec<u8> {
    match rom.get(0..4) {
        Some([0x37, 0x80, 0x40, 0x12]) => {
            for c in rom.chunks_exact_mut(2) {
                c.swap(0, 1);
            }
        }
        Some([0x40, 0x12, 0x37, 0x80]) => {
            for c in rom.chunks_exact_mut(4) {
                c.reverse();
            }
        }
        _ => {}
    }
    rom
}

// --- Runtime du code recompilé (reçoit l'adresse de la machine) ---

fn n64<'a>(p: *mut N64) -> &'a mut N64 {
    // SAFETY : appelé par le code recompilé avec l'adresse de la machine qui l'exécute.
    unsafe { &mut *p }
}
/// Mise au point : appels du runtime (chargements, rangements, instructions par code d'opération).
pub static CALLS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
pub static RUNTIME_OPS: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];

extern "C" fn h_load(p: *mut N64, va: u32, kind: u32) -> u64 {
    let m = n64(p);
    match m.cpu.load(&mut m.bus, va, kind) {
        Some(v) => v,
        None => {
            m.cpu.fault = 1;
            0
        }
    }
}
extern "C" fn h_store(p: *mut N64, va: u32, v: u64, kind: u32) -> u32 {
    let m = n64(p);
    if !m.cpu.store(&mut m.bus, va, v, kind) {
        m.cpu.fault = 1;
        return 1;
    }
    (!m.bus.dirty_pages.is_empty() as u32) << 1
}
extern "C" fn h_runtime(p: *mut N64, op: u32) -> u32 {
    let m = n64(p);
    if m.cpu.exec_runtime(&mut m.bus, op) {
        m.cpu.fault = 1;
        return 1;
    }
    (!m.bus.dirty_pages.is_empty() as u32) << 1
}
extern "C" fn h_exception(p: *mut N64, code: u32) -> u32 {
    let m = n64(p);
    m.cpu.exception(code, None);
    m.cpu.fault = 1;
    1
}

/// Machine qui contient le RSP `r`.
fn n64_of_rsp<'a>(r: *mut Rsp) -> &'a mut N64 {
    // SAFETY : `r` est le champ `rsp` d'une N64 (repr(C)).
    unsafe { &mut *((r as *mut u8).sub(std::mem::offset_of!(N64, rsp)) as *mut N64) }
}
extern "C" fn hr_load(r: *mut Rsp, a: u32, kind: u32) -> u32 {
    let d = &n64_of_rsp(r).bus.dmem;
    let b = |i: u32| d[(a.wrapping_add(i) & 0xFFF) as usize] as u32;
    match kind {
        0 => b(0) as u8 as i8 as i32 as u32,
        1 => b(0),
        2 => ((b(0) << 8) | b(1)) as u16 as i16 as i32 as u32,
        3 => (b(0) << 8) | b(1),
        _ => (b(0) << 24) | (b(1) << 16) | (b(2) << 8) | b(3),
    }
}
extern "C" fn hr_store(r: *mut Rsp, a: u32, v: u32, kind: u32) -> u32 {
    let d = &mut n64_of_rsp(r).bus.dmem;
    let n = [1u32, 2, 4][kind as usize];
    for i in 0..n {
        d[(a.wrapping_add(i) & 0xFFF) as usize] = (v >> (8 * (n - 1 - i))) as u8;
    }
    0
}
extern "C" fn hr_mfc0(r: *mut Rsp, reg: u32) -> u32 {
    Rsp::cop0_read(&mut n64_of_rsp(r).bus, reg as usize)
}
extern "C" fn hr_mtc0(r: *mut Rsp, reg: u32, v: u32) -> u32 {
    Rsp::cop0_write(&mut n64_of_rsp(r).bus, reg as usize, v);
    0
}
pub static VU_OPS: [std::sync::atomic::AtomicU64; 128] = [const { std::sync::atomic::AtomicU64::new(0) }; 128];

extern "C" fn hr_cop2(r: *mut Rsp, op: u32) -> u32 {
    // SAFETY : état du RSP reçu du code recompilé.
    unsafe { (*r).cop2(op) };
    0
}
extern "C" fn hr_lwc2(r: *mut Rsp, op: u32) -> u32 {
    let m = n64_of_rsp(r);
    let base = m.rsp.r[((op >> 21) & 31) as usize];
    m.rsp.vload(&m.bus.dmem, op, base);
    0
}
extern "C" fn hr_swc2(r: *mut Rsp, op: u32) -> u32 {
    let m = n64_of_rsp(r);
    let base = m.rsp.r[((op >> 21) & 31) as usize];
    m.rsp.vstore(&mut m.bus.dmem, op, base);
    0
}
extern "C" fn hr_break(r: *mut Rsp) -> u32 {
    let m = n64_of_rsp(r);
    m.bus.sp_status |= bus::SP_HALT | bus::SP_BROKE;
    if m.bus.sp_status & bus::SP_INTR_BREAK != 0 {
        m.bus.raise(MI_SP);
    }
    0
}

/// RDP sur un autre cœur : il reçoit les listes de commandes et dessine dans la RDRAM pendant que la
/// console continue (les jeux dessinent dans une image pendant qu'une autre est affichée).
/// Dessin du RDP sur d'autres cœurs : plusieurs fils, chacun ses lignes de l'image (une sur n) ; tous
/// lisent les mêmes commandes et s'attendent avant de charger une texture prise dans une image dessinée.
/// Paquet de commandes du RDP.
/// Commandes du RDP à plat : pour chacune (ou chaque marqueur), sa longueur en mots puis ses mots.
type RdpBatch = Vec<u64>;

/// Commandes (et marqueurs : [u64::MAX, écritures en RDRAM], [u64::MAX − 1, lumière], [u64::MAX − 2,
/// lissage 2D]) d'un paquet à plat données au RDP.
/// Rend le nombre d'images présentées (repères [u64::MAX − 3, origine, octets, largeur, w, h, numéro]).
fn run_batch(rdp: &mut Rdp, batch: &[u64], rdram: &mut [u8]) -> u64 {
    let mut i = 0;
    let mut shown = 0;
    while i < batch.len() {
        let n = batch[i] as usize;
        let words = &batch[i + 1..i + 1 + n];
        i += 1 + n;
        if n == 7 && words[0] == u64::MAX - 3 {
            present_on_worker(rdp, words, rdram);
            shown += 1;
            continue;
        }
        if n == 2 && words[0] == u64::MAX {
            if let Some(g) = &rdp.gpu {
                g.lock().unwrap().epoch = words[1];
            }
            continue;
        }
        if n == 2 && words[0] == u64::MAX - 1 {
            rdp.light = Some(gfx_lights::Light::unpack(words[1]));
            continue;
        }
        if n == 2 && words[0] == u64::MAX - 2 {
            rdp.smooth_2d = words[1] as u8;
            continue;
        }
        rdp.needs_sync(words, rdram);
        rdp.command(words, rdram);
    }
    shown
}

/// Image du VI présentée par le fil du RDP (dans l'ordre des commandes, sans que la console l'attende) :
/// l'image dessinée par le processeur graphique, sinon celle de la RDRAM (le jeu l'a écrite lui-même).
fn present_on_worker(rdp: &mut Rdp, w: &[u64], rdram: &mut [u8]) {
    let (origin, bpp, fb_w, ww, hh, seq) = (w[1] as u32, w[2] as u32, w[3] as u32, w[4] as u32, w[5] as u32, w[6]);
    let Some(g) = &rdp.gpu else { return };
    let mut g = g.lock().unwrap();
    let Some(view) = g.view.clone() else { return };
    g.apply_ready(rdram, false);
    let shown = bpp != 0 && g.present_view(origin, bpp, fb_w, ww, hh).is_some();
    if !shown {
        let (px, pw, ph) = vi_cpu_frame(rdram, origin, bpp, fb_w, ww, hh);
        view.upload(&px, pw, ph);
        g.forget_shown();
    }
    drop(g);
    view.presented(seq);
}

/// Image du VI lue en RDRAM (bpp 0 : écran noir de 320 × 240).
fn vi_cpu_frame(rdram: &[u8], origin: u32, bpp: u32, fb_w: u32, w: u32, h: u32) -> (Vec<u32>, u32, u32) {
    if bpp == 0 {
        return (vec![0xFF00_0000; 320 * 240], 320, 240);
    }
    let mut frame = Vec::with_capacity((w * h) as usize);
    let m = rdram.len() - 1;
    for y in 0..h {
        for x in 0..w {
            let i = y * fb_w + x;
            let px = if bpp == 4 {
                let a = (origin + i * 4) as usize & m;
                let (r, g, b) = (rdram[a], rdram[(a + 1) & m], rdram[(a + 2) & m]);
                0xFF00_0000 | (b as u32) << 16 | (g as u32) << 8 | r as u32
            } else {
                let a = (origin + i * 2) as usize & m;
                let c = u16::from_be_bytes([rdram[a], rdram[(a + 1) & m]]) as u32;
                let (r, g, b) = ((c >> 11) & 31, (c >> 6) & 31, (c >> 1) & 31);
                let e = |v: u32| (v << 3) | (v >> 2);
                0xFF00_0000 | e(b) << 16 | e(g) << 8 | e(r)
            };
            frame.push(px);
        }
    }
    (frame, w, h)
}
/// Code traduit gardé pour les parties suivantes (clé, longueur, empreinte du code du jeu, code machine).
#[derive(Default, Clone)]
struct CodeKept {
    vr: Vec<(u32, u32, u64, std::sync::Arc<[u8]>)>,
    rsp: Vec<(u32, Vec<u32>, std::sync::Arc<[u8]>)>,
    tlb: Vec<((u32, u32, u32), u32, u64, u32, std::sync::Arc<[u8]>)>,
}

impl CodeKept {
    /// Contenu du fichier du code traduit.
    fn image(&self, rom: u64) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&N64::code_build().to_le_bytes());
        out.extend_from_slice(&rom.to_le_bytes());
        out.extend_from_slice(&(self.vr.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.rsp.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.tlb.len() as u32).to_le_bytes());
        for (key, len, h, code) in &self.vr {
            out.extend_from_slice(&key.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&h.to_le_bytes());
            out.extend_from_slice(&(code.len() as u32).to_le_bytes());
            out.extend_from_slice(code);
        }
        for (pc, words, code) in &self.rsp {
            out.extend_from_slice(&pc.to_le_bytes());
            out.extend_from_slice(&(words.len() as u32).to_le_bytes());
            for w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out.extend_from_slice(&(code.len() as u32).to_le_bytes());
            out.extend_from_slice(code);
        }
        for (tk, len, h, sw, code) in &self.tlb {
            for v in [tk.0, tk.1, tk.2, *len] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&h.to_le_bytes());
            out.extend_from_slice(&sw.to_le_bytes());
            out.extend_from_slice(&(code.len() as u32).to_le_bytes());
            out.extend_from_slice(code);
        }
        out
    }
}

type GpuShared = std::sync::Arc<std::sync::Mutex<rdp_gpu::GpuRdp>>;

/// RDP sur un autre cœur : il lit les listes de commandes et prépare les primitives pour le processeur
/// graphique pendant que la console continue.
struct RdpWorker {
    tx: std::sync::mpsc::Sender<RdpBatch>,
    pending: std::sync::Arc<(std::sync::Mutex<usize>, std::sync::Condvar)>,
    /// Commandes gardées jusqu'à former un paquet (fin d'image ou 512 commandes) : GoldenEye en envoie
    /// des milliers de petits morceaux par image.
    queued: std::cell::RefCell<Vec<u64>>,
    /// Images demandées au fil et pas encore présentées.
    frames: std::sync::Arc<(std::sync::Mutex<u64>, std::sync::Condvar)>,
}

struct RdramPtr(*mut u8, usize);
// SAFETY : la RDRAM n'est jamais réallouée ; le fil du RDP n'y écrit que les pixels dessinés.
unsafe impl Send for RdramPtr {}

impl RdpWorker {
    fn start(mut rdp: Rdp, rdram: &mut [u8]) -> RdpWorker {
        let pending = std::sync::Arc::new((std::sync::Mutex::new(0usize), std::sync::Condvar::new()));
        let (tx, rx) = std::sync::mpsc::channel::<RdpBatch>();
        let p2 = pending.clone();
        let frames = std::sync::Arc::new((std::sync::Mutex::new(0u64), std::sync::Condvar::new()));
        let f2 = frames.clone();
        let mem = RdramPtr(rdram.as_mut_ptr(), rdram.len());
        std::thread::spawn(move || {
            // Android : priorité de l'affichage (comme le fil de l'émulation), sinon le fil peut tomber sur
            // un cœur lent, où relire ce que le processeur graphique a dessiné est trois fois plus lent.
            crate::pool::worker_thread();
            let mem = mem;
            // SAFETY : voir RdramPtr.
            let rdram = unsafe { std::slice::from_raw_parts_mut(mem.0, mem.1) };
            while let Ok(batch) = rx.recv() {
                let shown = run_batch(&mut rdp, &batch, rdram);
                if shown > 0 {
                    let (m, cv) = &*f2;
                    *m.lock().unwrap() -= shown;
                    cv.notify_all();
                }
                let (m, cv) = &*p2;
                *m.lock().unwrap() -= 1;
                cv.notify_all();
            }
        });
        RdpWorker { tx, pending, queued: std::cell::RefCell::new(Vec::new()), frames }
    }

    /// Commandes à dessiner (paquet à plat, marqueurs `head` en tête) : envoyées en paquet à la fin d'une
    /// liste (« sync full ») ou passé 4096 mots.
    fn send(&self, head: &[u64], batch: &[u64], sync_full: bool) {
        let full = {
            let mut q = self.queued.borrow_mut();
            q.extend_from_slice(head);
            q.extend_from_slice(batch);
            sync_full || q.len() >= 4096
        };
        if full {
            self.flush();
        }
    }

    /// Paquet en attente envoyé au fil.
    fn flush(&self) {
        let batch = std::mem::take(&mut *self.queued.borrow_mut());
        if batch.is_empty() {
            return;
        }
        *self.pending.0.lock().unwrap() += 1;
        if self.tx.send(batch).is_err() {
            *self.pending.0.lock().unwrap() -= 1;
        }
    }

    /// Image à présenter par le fil (envoyée tout de suite) ; au-delà de deux images d'avance, attend.
    fn present(&self, marker: [u64; 7]) {
        {
            let (m, _) = &*self.frames;
            *m.lock().unwrap() += 1;
        }
        let mut b = vec![7u64];
        b.extend_from_slice(&marker);
        self.send(&[], &b, true);
        let (m, cv) = &*self.frames;
        let mut n = m.lock().unwrap();
        while *n > 2 {
            n = cv.wait(n).unwrap();
        }
    }

    fn wait_idle(&self) {
        self.flush();
        let (m, cv) = &*self.pending;
        let mut n = m.lock().unwrap();
        while *n > 0 {
            n = cv.wait(n).unwrap();
        }
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

impl N64 {
    pub fn new(rom: Vec<u8>, dir: Option<&Path>, recompile: bool) -> Result<Box<N64>, String> {
        if rom.len() < 0x101000 {
            return Err("fichier trop court pour une cartouche de Nintendo 64".into());
        }
        let rom = normalize(rom);
        if rom[0..4] != [0x80, 0x37, 0x12, 0x40] {
            return Err("en-tête de cartouche de Nintendo 64 non reconnu".into());
        }
        // Région : codes européens et australiens en PAL.
        let pal = matches!(rom[0x3E], b'D' | b'F' | b'I' | b'P' | b'S' | b'U' | b'X' | b'Y');
        // Puce de protection (CIC) : d'après le programme de démarrage de la cartouche.
        let cic = match crc32(&rom[0x40..0x1000]) {
            0x6170_A4A1 => 6101,
            0x90BB_6CB5 => 6102,
            0x0B05_0EE0 => 6103,
            0x98BC_2C86 => 6105,
            0xACC8_580A => 6106,
            _ => 6102,
        };
        let mut n = Box::new(N64 {
            cpu: Vr4300::new(),
            bus: N64Bus::new(rom, pal),
            rsp: Rsp::default(),
            rdp: Rdp::default(),
            rdp_worker: None,
            gpu: None,
            view: None,
            gpu_error: None,
            jit: None,
            page_blocks: HashMap::new(),
            block_info: HashMap::new(),
            retired: HashMap::new(),
            code_kept: CodeKept::default(),
            code_unsaved: false,
            code_new_at: None,
            tlb_blocks: HashMap::new(),
            rsp_by_code: HashMap::new(),
            tlb_keys: HashMap::new(),
            idle_blocks: std::collections::HashSet::new(),
            fast_blocks: vec![(1, false, 0); 1 << 16],
            fast_tlb: vec![(1, false, 0, 0); 1 << 12],
            tlb_retired: HashMap::new(),
            fast_rsp: vec![0; 1024],
            next_tlb_key: 0x6000_0000,
            rsp_blocks: HashMap::new(),
            imem_hash: 0,
            next_rsp_key: 0x2000_0000,
            rsp_entry: None,
            rsp_blocks_run: 0,
            blocks_run: 0,
            verify: false,
            mismatches: 0,
            verify_log: Vec::new(),
            rsp_instructions: 0,
            t_rsp: Default::default(),
            t_rdp: Default::default(),
            rdp_epoch_sent: 0,
            t_total: Default::default(),
            rdp_commands: 0,
            dir: dir.map(Path::to_path_buf),
            cic,
            instructions: 0,
            rsp_tasks: 0,
            frame: vec![0xFF00_0000; 320 * 240],
            width: 320,
            height: 240,
            audio: Vec::new(),
            ai_pos: 0.0,
            audio_frac: 0.0,
            history: Vec::new(),
            dumped: false,
            frames: 0,
            dbg_hist: std::env::var("N64_TRACE_HIST").is_ok(),
            dbg_watch: std::env::var("N64_WATCH").ok().and_then(|v| u32::from_str_radix(&v, 16).ok()),
            dbg_int: std::env::var("N64_TRACE_INT").is_ok(),
            dbg_task: std::env::var("N64_TRACE_TASK").is_ok(),
            gfx_track: None,
            gfx_lights: std::env::var_os("N64_LIGHTS").is_some(),
            gfx_off_pending: false,
            smooth_2d_pending: std::env::var("N64_SMOOTH2D").ok().map(|v| v.parse().unwrap_or(1)),
            gfx_stats: [0; 6],
            dbg_no_fast: std::env::var("N64_NO_FAST").is_ok(),
            dbg_rsp_interp: std::env::var("N64_RSP_INTERP").is_ok(),
            dbg_verify_rsp: std::env::var("N64_VERIFY_RSP").is_ok(),
            dbg_prof: std::env::var("N64_PROF").is_ok(),
            t_blocks: Default::default(),
            t_rsp_blocks: Default::default(),
            real_instructions: 0,
            prof_hist: HashMap::new(),
            t_compile: Default::default(),
            reused: 0,
            ahead: None,
            compiled: 0,
        });
        if recompile {
            // Sans optimisations : blocs courts (registres en mémoire) aussi rapides, traduits bien plus
            // vite (moins d'à-coups quand du code nouveau arrive).
            n.jit = Some(Jit::with_opt(dir, crate::jit::hash(&n.bus.rom), "none")?);
            n.load_code();
            if std::env::var("N64_AHEAD").as_deref() != Ok("0") {
                n.ahead = n.jit.as_ref().map(|j| ahead::Ahead::new(&j.isa));
            }
        }
        let h = &mut n.cpu.helpers;
        h[recomp::H_LOAD] = h_load as *const () as usize;
        h[recomp::H_STORE] = h_store as *const () as usize;
        h[recomp::H_RUNTIME] = h_runtime as *const () as usize;
        h[recomp::H_EXCEPTION] = h_exception as *const () as usize;
        let h = &mut n.rsp.helpers;
        h[rsp_recomp::H_LOAD] = hr_load as *const () as usize;
        h[rsp_recomp::H_STORE] = hr_store as *const () as usize;
        h[rsp_recomp::H_MFC0] = hr_mfc0 as *const () as usize;
        h[rsp_recomp::H_MTC0] = hr_mtc0 as *const () as usize;
        h[rsp_recomp::H_COP2] = hr_cop2 as *const () as usize;
        h[rsp_recomp::H_LWC2] = hr_lwc2 as *const () as usize;
        h[rsp_recomp::H_SWC2] = hr_swc2 as *const () as usize;
        h[rsp_recomp::H_BREAK] = hr_break as *const () as usize;
        h[rsp_recomp::H_RCP] = rsp::rcp_fn as *const () as usize;
        h[rsp_recomp::H_RSQ] = rsp::rsq_fn as *const () as usize;
        for (i, f) in rsp::vu_functions().into_iter().enumerate() {
            h[rsp_recomp::H_VU + i] = f;
        }
        n.boot();
        if let Some(save) = n.save_path().and_then(|p| std::fs::read(p).ok()) {
            n.load_ram(&save);
        }
        n.start_gpu(dir);
        Ok(n)
    }

    pub fn title(&self) -> String {
        let t = &self.bus.rom[0x20..0x34];
        t.iter().map(|&c| if c.is_ascii_graphic() || c == b' ' { c as char } else { ' ' }).collect::<String>().trim().to_string()
    }

    fn save_path(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join("cartouche.sav"))
    }

    /// Démarrage refait (sans la ROM du PIF ni le programme de démarrage de la console) : l'état que
    /// ce programme laisse à la fin, puis le premier Mo du jeu copié en RDRAM et le saut à son entrée.
    fn boot(&mut self) {
        let rom = self.bus.rom.clone();
        let entry = u32::from_be_bytes([rom[8], rom[9], rom[10], rom[11]]);
        let seed: u64 = match self.cic {
            6101 | 6102 => 0x3F,
            6103 => 0x78,
            6105 => 0x91,
            6106 => 0x85,
            _ => 0x3F,
        };
        let sx = |v: u32| v as i32 as i64 as u64;
        let c = &mut self.cpu;
        c.gpr[11] = sx(0xA400_0040);
        c.gpr[19] = 0; // cartouche
        c.gpr[20] = if self.bus.pal { 0 } else { 1 }; // téléviseur
        c.gpr[21] = 0; // démarrage à froid
        c.gpr[22] = seed;
        c.gpr[23] = 0;
        c.gpr[29] = sx(0xA400_1FF0);
        c.gpr[31] = sx(0xA400_1550);
        c.set_pc(sx(entry));
        // Réglages de l'interface parallèle d'après l'en-tête.
        self.bus.pi[5] = rom[3] as u32; // latence
        self.bus.pi[6] = rom[2] as u32; // durée d'impulsion
        self.bus.pi[7] = (rom[1] & 0x0F) as u32; // taille de page
        self.bus.pi[8] = (rom[1] >> 4) as u32; // relâchement
        // Programme de démarrage en DMEM, premier Mo du jeu en RDRAM.
        self.bus.dmem.copy_from_slice(&rom[0..0x1000]);
        let dst = (entry & 0x00FF_FFFF) as usize;
        let n = 0x10_0000.min(rom.len() - 0x1000);
        self.bus.rdram[dst..dst + n].copy_from_slice(&rom[0x1000..0x1000 + n]);
        // Variables du système laissées par le démarrage : type de téléviseur, de support, adresse de la
        // cartouche, type de démarrage, puce, version, taille de la RDRAM (8 Mo, extension comprise).
        let tv = if self.bus.pal { 0 } else { 1 };
        for (at, v) in [(0x300usize, tv), (0x304, 0), (0x308, 0xB000_0000u32), (0x30C, 0), (0x310, seed as u32), (0x314, 0), (0x318, 8 << 20)] {
            self.bus.rdram[at..at + 4].copy_from_slice(&v.to_be_bytes());
        }
        if self.cic == 6105 {
            self.bus.rdram[0x3F0..0x3F4].copy_from_slice(&(8u32 << 20).to_be_bytes());
        }
        self.bus.ri = [0x0E, 0x40, 0, 0x14, 0, 0, 0, 0];
        self.bus.vi[0] = 0;
    }

    /// Le RSP lancé par le processeur tourne jusqu'à son arrêt (BREAK, ou HALT écrit par lui-même).
    fn run_rsp(&mut self) {
        let t0 = std::time::Instant::now();
        let rdp0 = self.t_rdp;
        self.run_rsp_inner();
        self.t_rsp += t0.elapsed() - (self.t_rdp - rdp0);
    }

    fn run_rsp_inner(&mut self) {
        self.bus.sp_started = false;
        self.rsp_tasks += 1;
        if self.dbg_task {
            let d = |o: usize| u32::from_be_bytes([self.bus.dmem[0xFC0 + o], self.bus.dmem[0xFC1 + o], self.bus.dmem[0xFC2 + o], self.bus.dmem[0xFC3 + o]]);
            eprintln!("tâche RSP : type {} drapeaux {:X} microcode {:08X} ({:X}) données {:08X} ({:X}) PC RSP {:03X}", d(0), d(4), d(0x10), d(0x14), d(0x30), d(0x34), self.bus.sp_pc);
        }
        self.start_gfx_track();
        self.rsp.set_pc(self.bus.sp_pc);
        let mut n = 0u64;
        while n < 20_000_000 {
            let c = if self.jit.is_some() && !self.dbg_rsp_interp {
                self.exec_rsp_block()
            } else {
                self.rsp.step(&mut self.bus);
                1
            };
            n += c as u64;
            if self.bus.dp_pending {
                self.run_rdp();
            }
            if self.bus.sp_status & bus::SP_HALT != 0 {
                break;
            }
        }
        self.rsp_instructions += n;
        self.bus.sp_pc = self.rsp.pc;
        let _ = MI_SP;
    }

    /// Tâche graphique (type 1) d'un microcode F3DEX2 : lumières suivies dans sa display list.
    fn start_gfx_track(&mut self) {
        if !self.gfx_lights {
            return;
        }
        let d = |o: usize| u32::from_be_bytes([self.bus.dmem[0xFC0 + o], self.bus.dmem[0xFC1 + o], self.bus.dmem[0xFC2 + o], self.bus.dmem[0xFC3 + o]]);
        // Seulement une nouvelle tâche graphique : les tâches du son passent entre deux morceaux, et une
        // tâche reprise (OS_TASK_YIELDED, bit 0) continue sa liste.
        if d(0) != 1 || d(4) & 1 != 0 {
            return;
        }
        if let Some(t) = self.gfx_track.take() {
            for k in 0..3 {
                self.gfx_stats[k] += t.stats[k];
            }
            self.gfx_stats[5] += t.stats[3];
        }
        let Some(name) = gfx_lights::ucode_name(&self.bus.rdram, d(0x18), d(0x1C)) else { return };
        self.gfx_stats[3] += 1;
        if !gfx_lights::is_f3dex2(&name) {
            return;
        }
        let t = gfx_lights::Track::walk(&self.bus.rdram, d(0x30));
        self.gfx_stats[4] += t.len().0 as u64;
        self.gfx_track = Some(t);
    }

    /// Bilan du suivi des lumières (essais).
    pub fn gfx_light_stats(&self) -> String {
        let s = &self.gfx_stats;
        format!("Relief des textures : {} tâches graphiques, {} commandes du RDP retrouvées sur {}, {} changements de lumière", s[3], s[1], s[0], s[2])
    }

    /// Un bloc du RSP (traduit maintenant s'il ne l'est pas) ; rend ses instructions.
    fn exec_rsp_block(&mut self) -> u32 {
        if self.bus.imem_dirty {
            self.bus.imem_dirty = false;
            self.imem_hash = crate::jit::hash_fast(&self.bus.imem);
            self.fast_rsp.fill(0);
        }
        let pc = self.rsp.pc & 0xFFC;
        let cached = self.fast_rsp[(pc >> 2) as usize];
        let f = if cached != 0 {
            // SAFETY : bloc traduit pour le microcode courant.
            unsafe { std::mem::transmute::<usize, BlockFn>(cached) }
        } else {
            let f = self.rsp_block_slow(pc);
            self.fast_rsp[(pc >> 2) as usize] = f as usize;
            f
        };
        self.rsp_blocks_run += 1;
        self.rsp.dmem_ptr = self.bus.dmem.as_mut_ptr() as usize;
        self.rsp.fast_ptr = self.fast_rsp.as_ptr() as usize;
        if self.verify || self.dbg_verify_rsp {
            return self.run_verified_rsp(f);
        }
        let t0 = if self.dbg_prof { Some(std::time::Instant::now()) } else { None };
        // SAFETY : bloc traduit pour ce RSP ; le runtime retrouve la machine depuis son adresse.
        let n = unsafe { self.call_rsp(f) };
        if let Some(t0) = t0 {
            self.t_rsp_blocks += t0.elapsed();
        }
        n
    }

    /// Appel d'un bloc du RSP (et de ceux qu'il enchaîne) par l'entrée traduite.
    ///
    /// # Safety
    /// `f` : bloc du RSP traduit pour le microcode courant.
    unsafe fn call_rsp(&mut self, f: BlockFn) -> u32 {
        let entry = match self.rsp_entry {
            Some(e) => e,
            None => {
                let jit = self.jit.as_mut().unwrap();
                let func = rsp_recomp::build_entry(&*jit.isa);
                let key = self.next_rsp_key;
                self.next_rsp_key += 1;
                let (g, _) = jit.compile_code(key, func).expect("RSP : entrée non traduite");
                // SAFETY : fonction (RSP, bloc) → u32 en convention C, produite ci-dessus.
                let e = unsafe { std::mem::transmute::<BlockFn, unsafe extern "C" fn(*mut u8, usize) -> u32>(g) };
                self.rsp_entry = Some(e);
                e
            }
        };
        unsafe { entry(&mut self.rsp as *mut Rsp as *mut u8, f as usize) }
    }

    fn rsp_block_slow(&mut self, pc: u32) -> BlockFn {
        match self.rsp_blocks.get(&(self.imem_hash, pc)) {
            Some(&f) => f,
            None => {
                // Même code à cette adresse sous une autre mémoire de code (le microcode charge des
                // morceaux à la demande) : bloc repris sans retraduction.
                let word = |imem: &[u8], a: u32| {
                    let i = (a & 0xFFC) as usize;
                    u32::from_be_bytes([imem[i], imem[i + 1], imem[i + 2], imem[i + 3]])
                };
                if let Some(list) = self.rsp_by_code.get(&pc) {
                    for (words, f) in list {
                        if words.iter().enumerate().all(|(i, &w)| word(&self.bus.imem, pc + 4 * i as u32) == w) {
                            let f = *f;
                            self.rsp_blocks.insert((self.imem_hash, pc), f);
                            return f;
                        }
                    }
                }
                let ready = self.rsp_ahead(pc);
                let jit = self.jit.as_mut().unwrap();
                let imem = &self.bus.imem;
                let code = |a: u32| word(imem, a);
                let key = self.next_rsp_key;
                self.next_rsp_key += 1;
                let (f, bytes, instructions) = match ready {
                    Some(d) => {
                        let f = jit.place(&d.bytes).unwrap_or_else(|e| panic!("RSP : bloc {pc:03X} non placé : {e}"));
                        jit.insert(key, f);
                        (f, d.bytes, d.len)
                    }
                    None => {
                        let built = rsp_recomp::build(&*jit.isa, &code, pc, rsp_recomp::MAX_INSTRUCTIONS);
                        match jit.compile_code(key, built.func) {
                            Ok((f, b)) => (f, b, built.instructions as u32),
                            Err(e) => panic!("RSP : bloc {pc:03X} non traduit : {e}"),
                        }
                    }
                };
                self.rsp_blocks.insert((self.imem_hash, pc), f);
                // Mots lus par le bloc (créneau de retard compris).
                let words: Vec<u32> = (0..instructions + 1).map(|i| word(&self.bus.imem, pc + 4 * i)).collect();
                self.code_kept.rsp.push((pc, words.clone(), bytes.into()));
                self.code_unsaved = true;
                self.note_new_code();
                self.rsp_by_code.entry(pc).or_default().push((words, f));
                f
            }
        }
    }

    /// Bloc du RSP traduit d'avance ; sinon tous ceux que le microcode peut atteindre depuis celui-ci sont
    /// demandés (les suivants seront prêts, ou presque).
    fn rsp_ahead(&mut self, pc: u32) -> Option<ahead::Done> {
        let ahead = self.ahead.as_mut()?;
        let imem = &self.bus.imem;
        let code = |a: u32| {
            let i = (a & 0xFFC) as usize;
            u32::from_be_bytes([imem[i], imem[i + 1], imem[i + 2], imem[i + 3]])
        };
        let (words, next) = ahead::scan_rsp(&code, pc);
        if let Some(d) = ahead.take(ahead::key(ahead::rsp_tag(pc), &words), &words) {
            return Some(d);
        }
        let mut seen = [false; 1024];
        seen[(pc >> 2) as usize] = true;
        let mut todo: std::collections::VecDeque<u32> = next.into_iter().flatten().collect();
        let mut jobs = Vec::new();
        while let Some(pc) = todo.pop_front() {
            if std::mem::replace(&mut seen[(pc >> 2) as usize], true) {
                continue;
            }
            let (words, next) = ahead::scan_rsp(&code, pc);
            todo.extend(next.into_iter().flatten());
            let known = self.rsp_blocks.contains_key(&(self.imem_hash, pc))
                || self.rsp_by_code.get(&pc).is_some_and(|l| l.iter().any(|(w, _)| w.iter().enumerate().all(|(i, &w)| code(pc + 4 * i as u32) == w)));
            if !known {
                jobs.push((1, ahead::key(ahead::rsp_tag(pc), &words), words));
            }
        }
        ahead.submit(jobs);
        None
    }

    /// Bloc du VR4300 en `va` : empreinte, mots, suites et adresse physique ; None s'il n'est pas traduisible
    /// d'avance (hors de la RDRAM, créneau de retard sur une autre page du TLB, mémoire vide).
    fn peek_block(&self, va: u32, fr: bool) -> Option<(ahead::Key, Vec<u32>, [Option<u32>; 2], u32)> {
        if va & 3 != 0 {
            return None;
        }
        let paddr = self.cpu.translate_quiet(va, false).ok()?;
        let direct = matches!(va >> 29, 4 | 5);
        if paddr as usize + 4 * recomp::MAX_INSTRUCTIONS + 4 > bus::RDRAM_SIZE || (!direct && va & 0xFFF == 0xFFC) {
            return None;
        }
        let bus = &self.bus;
        let (words, next) = ahead::scan_vr(&|a| bus.code_word(paddr.wrapping_add(a.wrapping_sub(va))), va);
        if words.iter().all(|&w| w == 0) {
            return None;
        }
        Some((ahead::key(ahead::vr_tag(va, fr), &words), words, next, paddr))
    }

    /// Bloc déjà traduit (en service, ou gardé d'avant avec le même contenu).
    fn block_known(&self, va: u32, paddr: u32, fr: bool) -> bool {
        let pk = paddr | if fr { 0x4000_0000 } else { 0 };
        if matches!(va >> 29, 4 | 5) {
            self.jit.as_ref().is_some_and(|j| j.get(pk).is_some())
                || self.retired.get(&pk).is_some_and(|l| l.iter().any(|&(_, len, h)| crate::jit::hash_fast(&self.bus.rdram[paddr as usize..(paddr + len) as usize]) == h))
        } else {
            self.tlb_blocks.contains_key(&(va, pk, 0))
                || self.tlb_retired.get(&(va, pk, 0)).is_some_and(|l| l.iter().any(|&(_, len, h, sw)| Self::tlb_content(&self.bus, paddr, 0, len) == Some((h, sw))))
        }
    }

    /// Blocs du VR4300 atteignables depuis `from` (ou laissés plus tôt), au plus `budget` regardés, demandés
    /// d'avance s'ils ne sont pas déjà traduits ; le reste est gardé pour les images suivantes.
    fn explore(&mut self, from: Option<[Option<u32>; 2]>, fr: bool, budget: usize) {
        let Some(mut ahead) = self.ahead.take() else { return };
        let mut todo: std::collections::VecDeque<(u32, u8)> = match from {
            Some(n) => n.into_iter().flatten().map(|a| (a, ahead::REACH)).collect(),
            None => std::mem::take(&mut ahead.later),
        };
        let mut jobs = Vec::new();
        for _ in 0..budget {
            let Some((va, depth)) = todo.pop_front() else { break };
            let Some((k, words, next, paddr)) = self.peek_block(va, fr) else { continue };
            if !ahead.visit(k, depth) {
                continue;
            }
            if depth > 0 {
                todo.extend(next.into_iter().flatten().map(|a| (a, depth - 1)));
            }
            if !self.block_known(va, paddr, fr) {
                jobs.push((ahead::REACH - depth, k, words));
            }
        }
        if ahead.later.len() < 50_000 {
            ahead.later.extend(todo);
        }
        ahead.submit(jobs);
        self.ahead = Some(ahead);
    }

    /// Fonctions que le jeu n'a pas encore appelées, cherchées dans la RDRAM par leur première instruction
    /// (ADDIU SP, SP, -n) et traduites d'avance en dernier : OoT en appelle beaucoup par des tables, que
    /// `explore` ne peut pas suivre. Une portion par image, et seulement tant que du code nouveau arrive.
    fn sweep(&mut self, fr: bool) {
        let Some(mut ahead) = self.ahead.take() else { return };
        let n = ahead.sweep_left.min(512 << 10);
        ahead.sweep_left -= n;
        for _ in 0..n / 4 {
            let at = ahead.sweep_at;
            ahead.sweep_at = (at + 4) % bus::RDRAM_SIZE;
            let d = &self.bus.rdram;
            if d[at] == 0x27 && d[at + 1] == 0xBD && d[at + 2] & 0x80 != 0 && d[at + 3] & 7 == 0 {
                ahead.found.push_back(0x8000_0000 | at as u32);
            }
        }
        let mut jobs = Vec::new();
        if !ahead.found.is_empty() && ahead.waiting() < 2000 {
            for _ in 0..2000 {
                let Some(va) = ahead.found.pop_front() else { break };
                let Some((k, words, next, paddr)) = self.peek_block(va, fr) else { continue };
                if !ahead.see(k) {
                    continue;
                }
                // (Le corps d'une fonction avant la suivante.)
                next.into_iter().rev().flatten().for_each(|a| ahead.found.push_front(a));
                if !self.block_known(va, paddr, fr) {
                    jobs.push((ahead::DEPTH, k, words));
                }
            }
        }
        ahead.submit(jobs);
        self.ahead = Some(ahead);
    }

    /// Essais : le bloc du RSP, puis l'interpréteur depuis le même état ; registres et DMEM comparés.
    fn run_verified_rsp(&mut self, f: BlockFn) -> u32 {
        // Registres du RSP et du RDP (un DMA lancé par le bloc les fait avancer) remis aussi.
        let regs = |b: &N64Bus| (b.sp_mem_addr, b.sp_dram_addr, b.sp_status, b.sp_semaphore, b.dp_start, b.dp_end, b.dp_current, b.dp_status, b.dp_pending, b.mi_intr);
        let (r0, dmem0, imem0, regs0) = (self.rsp.clone(), self.bus.dmem.clone(), self.bus.imem.clone(), regs(&self.bus));
        let start = self.rsp.pc;
        let n = unsafe { self.call_rsp(f) };
        let (rj, dmem_j) = (self.rsp.clone(), self.bus.dmem.clone());
        self.rsp = r0;
        self.bus.dmem = dmem0;
        self.bus.imem = imem0;
        let b = &mut self.bus;
        (b.sp_mem_addr, b.sp_dram_addr, b.sp_status, b.sp_semaphore, b.dp_start, b.dp_end, b.dp_current, b.dp_status, b.dp_pending, b.mi_intr) = regs0;
        for _ in 0..n {
            self.rsp.step(&mut self.bus);
        }
        let (r, j) = (&self.rsp, &rj);
        let mut diff = Vec::new();
        if r.r != j.r {
            diff.push("registres".to_string());
        }
        if r.vr != j.vr {
            diff.push("vecteurs".into());
        }
        if r.acc_hm != j.acc_hm || r.acc_l != j.acc_l || (r.vco_c, r.vco_ne, r.vcc_lo, r.vcc_hi, r.vce) != (j.vco_c, j.vco_ne, j.vcc_lo, j.vcc_hi, j.vce) || (r.div_in, r.div_out, r.div_dp) != (j.div_in, j.div_out, j.div_dp) {
            diff.push("accumulateurs/drapeaux".into());
        }
        if r.pc != j.pc || r.next_pc != j.next_pc {
            diff.push(format!("PC {:03X}/{:03X}≠{:03X}/{:03X}", r.pc, r.next_pc, j.pc, j.next_pc));
        }
        if self.bus.dmem != dmem_j {
            diff.push("DMEM".into());
        }
        if !diff.is_empty() {
            self.mismatches += 1;
            if self.dbg_verify_rsp && self.mismatches <= 30 {
                eprintln!("RSP bloc {start:03X} ({n} instructions) : {}", diff.join(", "));
            }
            if self.verify_log.len() < 30 {
                self.verify_log.push(format!("RSP bloc {start:03X} ({n} instructions) : {}", diff.join(", ")));
            }
        }
        n
    }

    /// RDP : exécute la liste de commandes (dessin dans la RDRAM) et signale la fin (« sync full »).
    fn run_rdp(&mut self) {
        // Temps mesuré en essais seulement : certains jeux (SM64) appellent le RDP à chaque commande, et
        // deux lectures de l'horloge par appel coûtaient ~2 % du fil principal.
        if self.dbg_prof {
            let t0 = std::time::Instant::now();
            self.run_rdp_inner();
            self.t_rdp += t0.elapsed();
        } else {
            self.run_rdp_inner();
        }
    }

    fn run_rdp_inner(&mut self) {
        self.bus.dp_pending = false;
        let from_dmem = self.bus.dp_status & 1 != 0;
        let mut cur = self.bus.dp_current;
        let end = self.bus.dp_end;
        // Paquet à plat : pour chaque commande (ou marqueur), sa longueur en mots puis ses mots.
        let mut head: Vec<u64> = Vec::new();
        let mut batch: Vec<u64> = Vec::with_capacity(((end.saturating_sub(cur)) / 8 + 16) as usize);
        let mut sync_full = false;
        let read = |b: &N64Bus, a: u32| -> u64 {
            if from_dmem {
                let i = (a & 0xFFF) as usize;
                if i + 8 <= 0x1000 {
                    return u64::from_be_bytes(b.dmem[i..i + 8].try_into().unwrap());
                }
            } else {
                let i = a as usize & (bus::RDRAM_SIZE - 1);
                if i + 8 <= bus::RDRAM_SIZE {
                    return u64::from_be_bytes(b.rdram[i..i + 8].try_into().unwrap());
                }
            }
            let mut v = 0u64;
            for k in 0..8 {
                let byte = if from_dmem { b.dmem[((a + k) & 0xFFF) as usize] } else { b.rdram[((a + k) as usize) & (bus::RDRAM_SIZE - 1)] };
                v = (v << 8) | byte as u64;
            }
            v
        };
        while cur < end {
            let w = read(&self.bus, cur);
            let cmd = ((w >> 56) & 0x3F) as u32;
            let len = match cmd {
                0x08 => 32,
                0x09 => 48,
                0x0A | 0x0C => 96,
                0x0B | 0x0D => 112,
                0x0E => 160,
                0x0F => 176,
                0x24 | 0x25 => 16,
                _ => 8,
            };
            if cur + len > end {
                break;
            }
            self.rdp_commands += 1;
            // Fin de liste : le jeu est prévenu tout de suite (le dessin peut se poursuivre à côté).
            if cmd == 0x29 {
                self.bus.raise(bus::MI_DP);
                sync_full = true;
            }
            if let Some(t) = &mut self.gfx_track {
                if let Some(l) = t.on_command(w) {
                    batch.extend_from_slice(&[2, u64::MAX - 1, l.pack()]);
                }
            }
            batch.push((len / 8) as u64);
            batch.push(w);
            for k in 1..len / 8 {
                batch.push(read(&self.bus, cur + k * 8));
            }
            cur += len;
        }
        self.bus.dp_current = cur;
        self.bus.dp_start = cur;
        if batch.is_empty() {
            return;
        }
        // Marqueur (deux mots, le premier u64::MAX) : écritures possibles en RDRAM à ce moment ; seulement
        // s'il a changé (dans une tâche du RSP, rien ne tourne côté processeur entre deux appels).
        let epoch = self.instructions.wrapping_add(self.bus.rdram_writes).max(1);
        if epoch != self.rdp_epoch_sent {
            self.rdp_epoch_sent = epoch;
            head.extend_from_slice(&[2, u64::MAX, epoch]);
        }
        if self.gfx_off_pending {
            self.gfx_off_pending = false;
            head.extend_from_slice(&[2, u64::MAX - 1, gfx_lights::Light { dir: [0.0; 3], strength: 0.0 }.pack()]);
        }
        if let Some(mode) = self.smooth_2d_pending.take() {
            head.extend_from_slice(&[2, u64::MAX - 2, mode as u64]);
        }
        if self.rdp_worker.is_none() && !self.verify && std::env::var_os("N64_SYNC_RDP").is_none() {
            self.rdp_worker = Some(RdpWorker::start(std::mem::take(&mut self.rdp), &mut self.bus.rdram));
        }
        match &self.rdp_worker {
            Some(w) => w.send(&head, &batch, sync_full),
            None => {
                let _ = run_batch(&mut self.rdp, &head, &mut self.bus.rdram);
                let _ = run_batch(&mut self.rdp, &batch, &mut self.bus.rdram);
            }
        }
    }

    /// Bloc traduit qui commence au PC (traduit maintenant s'il ne l'est pas) ; None : exception levée
    /// en lisant l'instruction.
    fn block(&mut self) -> Option<BlockFn> {
        let fr_now = self.cpu.cop0[12] & (1 << 26) != 0;
        let slot = ((self.cpu.pc >> 2) as usize) & (self.fast_blocks.len() - 1);
        let (cpc, cfr, cf) = self.fast_blocks[slot];
        // PC de KSEG0/1 (seuls gardés ici) : 32 bits étendus, comparés sur 32 bits ; 1 : case vide.
        if cpc as i32 as i64 as u64 == self.cpu.pc && cfr == fr_now {
            // SAFETY : fonction d'un bloc traduit encore valide (le cache est vidé avec les blocs).
            return Some(unsafe { std::mem::transmute::<usize, BlockFn>(cf) });
        }
        let tslot = ((self.cpu.pc >> 2) as usize) & (self.fast_tlb.len() - 1);
        let (tpc, tfr, tf, tg) = self.fast_tlb[tslot];
        if tpc as i32 as i64 as u64 == self.cpu.pc && tfr == fr_now && tg == self.cpu.tlb_gen {
            // SAFETY : comme plus haut ; même génération du TLB, donc même adresse physique.
            return Some(unsafe { std::mem::transmute::<usize, BlockFn>(tf) });
        }
        let gen = self.cpu.tlb_gen;
        let f = self.block_slow()?;
        if matches!((self.cpu.pc as u32) >> 29, 4 | 5) {
            self.fast_blocks[slot] = (self.cpu.pc as u32, fr_now, f as usize);
        } else if self.cpu.pc as u32 as i32 as i64 as u64 == self.cpu.pc && gen == self.cpu.tlb_gen {
            self.fast_tlb[tslot] = (self.cpu.pc as u32, fr_now, f as usize, gen);
        }
        Some(f)
    }

    fn block_slow(&mut self) -> Option<BlockFn> {
        let pc = self.cpu.pc as u32;
        if pc & 3 != 0 {
            self.cpu.exception(vr4300::EXC_ADEL, Some(pc));
            return None;
        }
        let paddr = match self.cpu.translate_quiet(pc, false) {
            Ok(p) => p,
            Err(code) => {
                self.cpu.exception(code, Some(pc));
                return None;
            }
        };
        let direct = matches!(pc >> 29, 4 | 5);
        // Saut sur le dernier mot d'une page traduite par le TLB : le créneau de retard est lu à son
        // adresse physique (page suivante) ; s'il n'est pas couvert, l'exception est levée comme par le
        // processeur (EPC sur le saut, bit BD).
        let mut slot_paddr = 0u32;
        if !direct && pc & 0xFFF == 0xFFC {
            match self.cpu.translate_quiet(pc.wrapping_add(4), false) {
                Ok(p) => slot_paddr = p,
                Err(code) => {
                    self.cpu.pc = pc.wrapping_add(4) as i32 as i64 as u64;
                    self.cpu.delay_slot = 1;
                    self.cpu.exception(code, Some(pc.wrapping_add(4)));
                    return None;
                }
            }
        }
        // Mode de la FPU dans la clé : un bloc est traduit pour un mode.
        let fr = self.cpu.cop0[12] & (1 << 26) != 0;
        let mode_bit = if fr { 0x4000_0000 } else { 0 };
        let jit = self.jit.as_mut().unwrap();
        if direct {
            if let Some(f) = jit.get(paddr | mode_bit) {
                return Some(f);
            }
            // Bloc déjà traduit pour ce même code : repris.
            if let Some(list) = self.retired.get(&(paddr | mode_bit)) {
                for &(f, len, h) in list {
                    let end = paddr as usize + len as usize;
                    if end <= bus::RDRAM_SIZE && crate::jit::hash_fast(&self.bus.rdram[paddr as usize..end]) == h {
                        let key = paddr | mode_bit;
                        jit.insert(key, f);
                        self.block_info.insert(key, (f, len, h));
                        self.mark_code(key, paddr, len);
                        self.reused += 1;
                        return Some(f);
                    }
                }
            }
        } else if let Some(&f) = self.tlb_blocks.get(&(pc, paddr | mode_bit, slot_paddr)) {
            return Some(f);
        } else if let Some(list) = self.tlb_retired.get(&(pc, paddr | mode_bit, slot_paddr)).cloned() {
            // Bloc du TLB déjà traduit pour ce même code (cette partie ou une précédente) : repris.
            for (f, len, h, sw) in list {
                if Self::tlb_content(&self.bus, paddr, slot_paddr, len) == Some((h, sw)) {
                    let key = self.next_tlb_key;
                    self.next_tlb_key += 1;
                    let tk = (pc, paddr | mode_bit, slot_paddr);
                    jit.insert(key, f);
                    self.tlb_blocks.insert(tk, f);
                    self.tlb_keys.insert(key, tk);
                    if slot_paddr != 0 && (slot_paddr as usize) < bus::RDRAM_SIZE {
                        self.mark_code(key, slot_paddr, 4);
                    }
                    self.mark_code(key, paddr, if slot_paddr != 0 { 4 } else { len });
                    self.reused += 1;
                    return Some(f);
                }
            }
        }
        let t_c = std::time::Instant::now();
        // Traduit d'avance ? Dans tous les cas, ses suites sont demandées.
        let mut ready = None;
        if self.ahead.is_some() && slot_paddr == 0 && pc as i32 as i64 as u64 == self.cpu.pc {
            let bus = &self.bus;
            let (words, next) = ahead::scan_vr(&|a| bus.code_word(paddr.wrapping_add(a.wrapping_sub(pc))), pc);
            self.explore(Some(next), fr, 32);
            let ahead = self.ahead.as_mut().unwrap();
            if direct {
                ahead.sweep_left = (ahead.sweep_left + (64 << 10)).min(bus::RDRAM_SIZE);
            }
            ready = ahead.take(ahead::key(ahead::vr_tag(pc, fr), &words), &words);
        }
        let jit = self.jit.as_mut().unwrap();
        let built = if ready.is_some() {
            None
        } else {
            let bus = &self.bus;
            let base_v = self.cpu.pc;
            let code = |va: u64| {
                let off = va.wrapping_sub(base_v) as u32;
                if slot_paddr != 0 && off >= 4 {
                    bus.code_word(slot_paddr.wrapping_add(off - 4))
                } else {
                    bus.code_word(paddr.wrapping_add(off))
                }
            };
            Some(recomp::build(&*jit.isa, &code, self.cpu.pc, recomp::MAX_INSTRUCTIONS, fr))
        };
        let key = if direct {
            paddr | mode_bit
        } else {
            let k = self.next_tlb_key;
            self.next_tlb_key += 1;
            k
        };
        let (f, bytes, len) = match (ready, built) {
            (Some(d), _) => {
                let f = jit.place(&d.bytes).unwrap_or_else(|e| panic!("VR4300 : bloc {pc:08X} non placé : {e}"));
                jit.insert(key, f);
                (f, d.bytes, d.len)
            }
            (None, Some(built)) => match jit.compile_code(key, built.func) {
                Ok((f, b)) => (f, b, built.end.wrapping_sub(self.cpu.pc) as u32),
                Err(e) => panic!("VR4300 : bloc {pc:08X} non traduit : {e}"),
            },
            _ => unreachable!(),
        };
        self.t_compile += t_c.elapsed();
        self.compiled += 1;
        if !direct {
            self.tlb_blocks.insert((pc, paddr | mode_bit, slot_paddr), f);
            self.tlb_keys.insert(key, (pc, paddr | mode_bit, slot_paddr));
            if slot_paddr != 0 && (slot_paddr as usize) < bus::RDRAM_SIZE {
                self.mark_code(key, slot_paddr, 4);
            }
        }
        let len = len.max(4);
        if !direct {
            if let Some((h, sw)) = Self::tlb_content(&self.bus, paddr, slot_paddr, len) {
                let tk = (pc, paddr | mode_bit, slot_paddr);
                self.tlb_retired.entry(tk).or_default().push((f, len, h, sw));
                self.code_kept.tlb.push((tk, len, h, sw, bytes.as_slice().into()));
                self.code_unsaved = true;
                self.note_new_code();
            }
        }
        if (paddr as usize) < bus::RDRAM_SIZE {
            let end = paddr as usize + len as usize;
            if direct && end <= bus::RDRAM_SIZE {
                let h = crate::jit::hash_fast(&self.bus.rdram[paddr as usize..end]);
                self.block_info.insert(key, (f, len, h));
                self.code_kept.vr.push((key, len, h, bytes.into()));
                self.code_unsaved = true;
                self.note_new_code();
            }
            self.mark_code(key, paddr, len);
        }
        Some(f)
    }

    /// Contenu d'un bloc du TLB (empreinte des mots en RDRAM, mot du créneau de retard s'il est sur la page
    /// suivante) ; None hors de la RDRAM (pas gardé).
    fn tlb_content(bus: &N64Bus, paddr: u32, slot_paddr: u32, len: u32) -> Option<(u64, u32)> {
        let n = if slot_paddr != 0 { 4 } else { len } as usize;
        let end = paddr as usize + n;
        if end > bus::RDRAM_SIZE || (slot_paddr != 0 && slot_paddr as usize + 4 > bus::RDRAM_SIZE) {
            return None;
        }
        let sw = if slot_paddr != 0 { bus.code_word(slot_paddr) } else { 0 };
        Some((crate::jit::hash_fast(&bus.rdram[paddr as usize..end]), sw))
    }

    /// Lignes de RDRAM couvertes par un bloc : marquées (une écriture les signale) et reliées au bloc.
    fn mark_code(&mut self, key: u32, paddr: u32, len: u32) {
        let first = paddr >> bus::CODE_SHIFT;
        let last = (paddr + len - 1).min(bus::RDRAM_SIZE as u32 - 1) >> bus::CODE_SHIFT;
        for line in first..=last {
            self.bus.code_pages[line as usize] = 1;
            self.page_blocks.entry(line).or_default().push(key);
        }
    }

    /// Fichier du code traduit, et empreinte de ce qui le produit (sources du recompilateur, version de
    /// Cranelift) : un fichier fait par un autre moteur est ignoré.
    fn code_file(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(format!("n64-code-{}.bin", std::env::consts::ARCH)))
    }

    fn code_build() -> u64 {
        let parts: [&str; 7] = [
            include_str!("recomp.rs"),
            include_str!("rsp_recomp.rs"),
            include_str!("vr4300.rs"),
            include_str!("rsp.rs"),
            include_str!("mod.rs"),
            include_str!("../jit/mod.rs"),
            include_str!("../../Cargo.toml"),
        ];
        let mut h = 0u64;
        for p in parts {
            h = h.rotate_left(7) ^ crate::jit::hash(p.as_bytes());
        }
        h
    }

    /// Code traduit lors des parties précédentes : rangé avec les blocs retirés (VR4300) et les blocs
    /// connus par leur contenu (RSP) ; chacun n'est repris que si le code du jeu est le même.
    fn load_code(&mut self) {
        let Some(path) = self.code_file() else { return };
        let Ok(data) = std::fs::read(&path) else { return };
        let mut at = 0usize;
        let mut rd = |n: usize| -> Option<&[u8]> {
            let r = data.get(at..at + n)?;
            at += n;
            Some(r)
        };
        let u32_ = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
        let u64_ = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
        let Some(head) = rd(28) else { return };
        if u64_(&head[0..8]) != Self::code_build() || Some(u64_(&head[8..16])) != self.jit.as_ref().map(|j| j.rom_hash) {
            return;
        }
        let (nvr, nrsp, ntlb) = (u32_(&head[16..20]) as usize, u32_(&head[20..24]) as usize, u32_(&head[24..28]) as usize);
        // Essais : N64_CODE_SKIP=vr,rsp,tlb ignore ces blocs gardés.
        let skip = std::env::var("N64_CODE_SKIP").unwrap_or_default();
        let jit = self.jit.as_mut().unwrap();
        let mut vr = Vec::with_capacity(nvr);
        for _ in 0..nvr {
            let Some(e) = rd(20) else { return };
            let (key, len, h, n) = (u32_(&e[0..4]), u32_(&e[4..8]), u64_(&e[8..16]), u32_(&e[16..20]) as usize);
            let Some(code) = rd(n) else { return };
            let Ok(f) = jit.place(code) else { return };
            if !skip.contains("vr") {
                self.retired.entry(key).or_default().push((f, len, h));
            }
            vr.push((key, len, h, code.into()));
        }
        let mut rsp = Vec::with_capacity(nrsp);
        for _ in 0..nrsp {
            let Some(e) = rd(8) else { return };
            let (pc, nw) = (u32_(&e[0..4]), u32_(&e[4..8]) as usize);
            let Some(w) = rd(nw * 4) else { return };
            let words: Vec<u32> = w.chunks_exact(4).map(u32_).collect();
            let Some(e) = rd(4) else { return };
            let Some(code) = rd(u32_(e) as usize) else { return };
            let Ok(f) = jit.place(code) else { return };
            if !skip.contains("rsp") {
                self.rsp_by_code.entry(pc).or_default().push((words.clone(), f));
            }
            rsp.push((pc, words, code.into()));
        }
        let mut tlb = Vec::with_capacity(ntlb);
        for _ in 0..ntlb {
            let Some(e) = rd(32) else { return };
            let tk = (u32_(&e[0..4]), u32_(&e[4..8]), u32_(&e[8..12]));
            let (len, h, sw, n) = (u32_(&e[12..16]), u64_(&e[16..24]), u32_(&e[24..28]), u32_(&e[28..32]) as usize);
            let Some(code) = rd(n) else { return };
            let Ok(f) = jit.place(code) else { return };
            if !skip.contains("tlb") {
                self.tlb_retired.entry(tk).or_default().push((f, len, h, sw));
            }
            tlb.push((tk, len, h, sw, code.into()));
        }
        self.code_kept = CodeKept { vr, rsp, tlb };
    }

    /// Code traduit écrit dans le dossier du jeu (s'il y en a de nouveau).
    fn note_new_code(&mut self) {
        let now = std::time::Instant::now();
        self.code_new_at = Some((self.code_new_at.map_or(now, |t| t.0), now));
    }

    /// Fichier du code écrit en cours de partie quand le moment s'y prête (voir `code_new_at`).
    fn save_code_maybe(&mut self) {
        let Some((first, last)) = self.code_new_at else { return };
        if last.elapsed().as_secs() < 3 && first.elapsed().as_secs() < 30 {
            return;
        }
        self.code_new_at = None;
        if let (Some(path), Some(jit)) = (self.code_file(), &self.jit) {
            self.code_unsaved = false;
            // (Le code est partagé, pas recopié : mis en fichier par l'autre fil, sans arrêt du jeu.)
            let (kept, rom) = (self.code_kept.clone(), jit.rom_hash);
            let _ = std::thread::Builder::new().name("cache code".into()).spawn(move || {
                let out = kept.image(rom);
                let tmp = path.with_extension("tmp2");
                if std::fs::write(&tmp, &out).is_ok() {
                    let _ = std::fs::rename(&tmp, &path);
                }
            });
        }
    }

    fn save_code(&mut self) {
        if !self.code_unsaved {
            return;
        }
        self.code_new_at = None;
        let (Some(path), Some(jit)) = (self.code_file(), &self.jit) else { return };
        let out = self.code_kept.image(jit.rom_hash);
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, &out).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
            self.code_unsaved = false;
        }
    }

    /// Blocs des pages de RDRAM réécrites oubliés.
    /// Blocs des pages de code écrites oubliés (test rapide en ligne : presque toujours rien à faire).
    #[inline(always)]
    fn forget_dirty_pages(&mut self) {
        if !self.bus.dirty_pages.is_empty() {
            self.forget_dirty_pages_slow();
        }
    }

    #[cold]
    #[inline(never)]
    fn forget_dirty_pages_slow(&mut self) {
        let Some(jit) = self.jit.as_mut() else {
            self.bus.dirty_pages.clear();
            return;
        };
        if self.bus.dirty_pages.is_empty() {
            return;
        }
        let mask = self.fast_blocks.len() - 1;
        for page in self.bus.dirty_pages.drain(..) {
            if let Some(keys) = self.page_blocks.remove(&page) {
                for k in keys {
                    // Case du bloc dans la table rapide (KSEG0/1 : mêmes bits bas que l'adresse physique)
                    // vidée ; seule elle peut le désigner (vider toute la table coûtait ~3 %).
                    self.fast_blocks[((k & 0x3FFF_FFFF) as usize >> 2) & mask] = (1, false, 0);
                    jit.remove(k);
                    if let Some(info) = self.block_info.remove(&k) {
                        let list = self.retired.entry(k).or_default();
                        if !list.iter().any(|x| x.2 == info.2 && x.1 == info.1) {
                            list.push(info);
                        }
                    }
                    if let Some(vp) = self.tlb_keys.remove(&k) {
                        let tm = self.fast_tlb.len() - 1;
                        self.fast_tlb[(vp.0 as usize >> 2) & tm] = (1, false, 0, 0);
                        self.tlb_blocks.remove(&vp);
                    }
                }
            }
        }
    }

    /// Un bloc du VR4300 ; rend ses instructions.
    fn exec_block(&mut self) -> u32 {
        self.forget_dirty_pages();
        let Some(f) = self.block() else { return 1 };
        self.blocks_run += 1;
        // Accès directs à la RDRAM (désactivés en essais : les écritures y sont notées).
        self.cpu.rdram_ptr = if self.verify || self.dbg_no_fast { 0 } else { self.bus.rdram.as_mut_ptr() as usize };
        self.cpu.code_pages_ptr = self.bus.code_pages.as_ptr() as usize;

        let t0 = if self.dbg_prof { Some(std::time::Instant::now()) } else { None };
        let n = if self.verify {
            self.run_verified(f)
        } else {
            // SAFETY : bloc traduit pour cette machine (processeur en tête, runtime dans `helpers`).
            unsafe { f(self as *mut N64 as *mut u8) }
        };
        if let Some(t0) = t0 {
            self.t_blocks += t0.elapsed();
            if n != IDLE {
                self.real_instructions += n as u64;
            }
        }
        if n == IDLE && self.verify {
            // Essais : pas de saut d'horloge, la boucle compte pour ses deux instructions.
            return 2;
        }
        // Pages écrites par ce bloc : oubliées avant le bloc suivant (appel en tête de exec_block).
        n
    }

    /// Essais : le bloc, puis l'interpréteur depuis le même état pour autant d'instructions ; registres
    /// et écritures en RDRAM comparés. La suite part du résultat de l'interpréteur (la référence).
    fn run_verified(&mut self, f: BlockFn) -> u32 {
        let cpu0 = self.cpu.clone();
        let rd = std::mem::take(&mut self.bus.rdram);
        let bus0 = self.bus.clone();
        self.bus.rdram = rd;
        let start = self.cpu.pc as u32;
        self.bus.wlog = Some(Vec::new());
        let n = unsafe { f(self as *mut N64 as *mut u8) };
        let log_j = self.bus.wlog.take().unwrap_or_default();
        let cpu_j = self.cpu.clone();
        self.bus.undo_writes(&log_j);
        let rd = std::mem::take(&mut self.bus.rdram);
        self.bus = bus0;
        self.bus.rdram = rd;
        self.cpu = cpu0;
        self.bus.wlog = Some(Vec::new());
        for _ in 0..n {
            self.cpu.step(&mut self.bus);
        }
        let log_i = self.bus.wlog.take().unwrap_or_default();
        let (r, j) = (&self.cpu, &cpu_j);
        let mut diff = Vec::new();
        for i in 0..32 {
            if r.gpr[i] != j.gpr[i] {
                diff.push(format!("r{i} {:016X}≠{:016X}", r.gpr[i], j.gpr[i]));
            }
            if r.fpr[i] != j.fpr[i] {
                diff.push(format!("f{i}"));
            }
        }
        if r.hi != j.hi || r.lo != j.lo {
            diff.push("HI/LO".into());
        }
        if r.pc != j.pc || r.next_pc != j.next_pc || r.delay_slot != j.delay_slot {
            diff.push(format!("PC {:08X}/{:08X}/{}≠{:08X}/{:08X}/{}", r.pc as u32, r.next_pc as u32, r.delay_slot, j.pc as u32, j.next_pc as u32, j.delay_slot));
        }
        if r.fcr31 != j.fcr31 || r.cop0[12] != j.cop0[12] || r.cop0[13] != j.cop0[13] || r.cop0[14] != j.cop0[14] {
            diff.push("FCR31/COP0".into());
        }
        let nl = |l: &[(u32, u8, u64, u64)]| l.iter().map(|w| (w.0, w.1, w.3)).collect::<Vec<_>>();
        if nl(&log_i) != nl(&log_j) {
            diff.push(format!("écritures {}≠{}", log_i.len(), log_j.len()));
        }
        if !diff.is_empty() {
            self.mismatches += 1;
            if self.verify_log.len() < 30 {
                self.verify_log.push(format!("bloc {start:08X} ({n} instructions) : {}", diff.join(", ")));
            }
        }
        n
    }

    fn run_cpu(&mut self, cycles: u64) {
        let end = self.cpu.cycles + cycles;
        let trace = self.dbg_hist;
        while self.cpu.cycles < end {
            let mi = self.bus.mi_pending();
            self.cpu.set_ip(2, mi);
            if self.cpu.check_interrupts() && self.dbg_int {
                eprintln!("interruption : MI {:02X} masque {:02X} cause {:08X} status {:08X}", self.bus.mi_intr, self.bus.mi_mask, self.cpu.cop0[13] as u32, self.cpu.cop0[12] as u32);
            }
            if trace && !(0x8024_2E40..0x8024_2E80).contains(&(self.cpu.pc as u32)) {
                let pc = self.cpu.pc as u32;
                let op = self.cpu.translate_quiet(pc, false).map(|p| vr4300::Bus::read32(&mut self.bus, p)).unwrap_or(0);
                self.history.push((pc, op, self.cpu.gpr[31] as u32, self.cpu.gpr[29] as u32));
                if self.history.len() > 400 {
                    self.history.remove(0);
                }
                let zeros = pc < 0x1000;
                if zeros && !self.dumped {
                    self.dumped = true;
                    for (p, o, ra, k0) in &self.history {
                        eprintln!("{p:08X} {o:08X}  ra {ra:08X} k0 {k0:08X}");
                    }
                }
            }
            if let Some(watch) = self.dbg_watch {
                if self.cpu.pc as u32 == watch {
                    eprintln!("[{}] appel {watch:08X} depuis {:08X} a0 {:08X} a1 {:08X} a2 {:08X}", self.frames, self.cpu.gpr[31] as u32, self.cpu.gpr[4] as u32, self.cpu.gpr[5] as u32, self.cpu.gpr[6] as u32);
                }
            }
            let pc0 = self.cpu.pc as u32;
            let mut c = if self.jit.is_some() {
                self.exec_block()
            } else {
                self.cpu.step(&mut self.bus)
            };
            if self.dbg_prof {
                let e = self.prof_hist.entry(pc0).or_default();
                e.0 += 1;
                e.1 += if c == IDLE { 0 } else { c as u64 };
            }
            if c == IDLE {
                c = (end - self.cpu.cycles).max(1) as u32;
            }
            self.instructions += c as u64;
            self.cpu.tick(c);
            if self.bus.sp_started {
                self.run_rsp();
            }
            if self.bus.dp_pending {
                self.run_rdp();
            }
        }
    }

    fn fps(&self) -> f64 {
        if self.bus.pal {
            50.0
        } else {
            60.0
        }
    }

    /// Fréquence du son choisie par le jeu.
    fn ai_rate(&self) -> f64 {
        let clock = if self.bus.pal { 49_656_530.0 } else { 48_681_812.0 };
        if self.bus.ai_dacrate == 0 {
            44_100.0
        } else {
            clock / (self.bus.ai_dacrate as f64 + 1.0)
        }
    }

    /// Son d'une ligne : lecture des tampons AI à leur fréquence, rééchantillonnés à 44,1 kHz.
    fn run_audio(&mut self, seconds: f64) {
        // Reste fractionnaire gardé d'une ligne à l'autre (2,8 échantillons par ligne : sans lui, un tiers
        // du son manquait).
        self.audio_frac += seconds * 44_100.0;
        let out_n = self.audio_frac as usize;
        self.audio_frac -= out_n as f64;
        let step = self.ai_rate() / 44_100.0;
        for _ in 0..out_n {
            let Some(&(addr, len)) = self.bus.ai_fifo.first() else {
                self.audio.push(0);
                self.audio.push(0);
                continue;
            };
            let frames = (len / 4) as f64;
            let i = self.ai_pos as u32;
            let m = bus::RDRAM_SIZE - 1;
            let at = |rd: &[u8], a: u32| -> (i32, i32) {
                let a = a as usize & m;
                (
                    i16::from_be_bytes([rd[a], rd[(a + 1) & m]]) as i32,
                    i16::from_be_bytes([rd[(a + 2) & m], rd[(a + 3) & m]]) as i32,
                )
            };
            // Interpolation linéaire entre deux échantillons (le suivant : même tampon, ou début du
            // suivant) : répéter les échantillons d'un son à 22 ou 32 kHz le rendait grinçant.
            let (l0, r0) = at(&self.bus.rdram, addr + i * 4);
            let (l1, r1) = if i + 1 < len / 4 {
                at(&self.bus.rdram, addr + (i + 1) * 4)
            } else if let Some(&(a2, _)) = self.bus.ai_fifo.get(1) {
                at(&self.bus.rdram, a2)
            } else {
                (l0, r0)
            };
            let f = self.ai_pos - i as f64;
            let lerp = |a: i32, b: i32| (a as f64 + (b - a) as f64 * f).round() as i16;
            self.audio.push(lerp(l0, l1));
            self.audio.push(lerp(r0, r1));
            self.ai_pos += step;
            self.bus.ai_played = (self.ai_pos.min(frames) as u32) * 4;
            if self.ai_pos >= frames {
                self.ai_pos -= frames;
                self.bus.ai_fifo.remove(0);
                self.bus.ai_played = (self.ai_pos as u32) * 4;
                if !self.bus.ai_fifo.is_empty() {
                    self.bus.raise(bus::MI_AI);
                } else {
                    self.ai_pos = 0.0;
                }
            }
        }
    }

    /// Image de la RDRAM désignée par le VI (16 ou 32 bits par pixel).
    fn scan_out(&mut self) {
        // Affichage sur le processeur graphique avec le RDP sur un autre cœur : l'image est présentée par
        // ce fil, dans l'ordre des commandes, sans que la console l'attende.
        let on_worker = self.rdp_worker.is_some() && self.view.is_some() && self.gpu.is_some();
        // Sinon le dessin en cours sur l'autre cœur doit être terminé.
        if !on_worker {
            if let Some(w) = &self.rdp_worker {
                w.wait_idle();
            }
        }
        let vi = &self.bus.vi;
        let ctrl = vi[0];
        let origin = vi[1] & 0x00FF_FFFF;
        let fb_w = (vi[2] & 0xFFF).max(1);
        let h_start = (vi[9] >> 16) & 0x3FF;
        let h_end = vi[9] & 0x3FF;
        let v_start = (vi[10] >> 16) & 0x3FF;
        let v_end = vi[10] & 0x3FF;
        let x_scale = (vi[12] & 0xFFF).max(1);
        let y_scale = (vi[13] & 0xFFF).max(1);
        let w = (((h_end.saturating_sub(h_start)) * x_scale) >> 10).clamp(1, 640);
        let h = ((((v_end.saturating_sub(v_start)) >> 1) * y_scale) >> 10).clamp(1, 480);
        if on_worker {
            let blank = ctrl & 3 < 2 || origin == 0;
            let bpp = if blank { 0 } else if ctrl & 3 == 3 { 4 } else { 2 };
            let seq = self.view.as_ref().unwrap().request();
            self.rdp_worker.as_ref().unwrap().present([u64::MAX - 3, origin as u64, bpp, fb_w as u64, w as u64, h as u64, seq]);
            return;
        }
        if ctrl & 3 < 2 || origin == 0 {
            self.width = 320;
            self.height = 240;
            self.frame.clear();
            self.frame.resize(320 * 240, 0xFF00_0000);
            self.to_view();
            return;
        }
        let bpp32 = ctrl & 3 == 3;
        if let (Some(g), Some(_)) = (&self.gpu, &self.view) {
            let mut g = g.lock().unwrap();
            g.apply_ready(&mut self.bus.rdram, false);
            if let Some((ow, oh)) = g.present_view(origin, if bpp32 { 4 } else { 2 }, fb_w, w, h) {
                self.width = ow;
                self.height = oh;
                return;
            }
        } else
        // Processeur graphique : recopies terminées appliquées, puis image (en résolution interne) qu'il a
        // dessinée.
        if let Some(g) = &self.gpu {
            g.lock().unwrap().apply_ready(&mut self.bus.rdram, false);
            if let Some((px, ow, oh)) = g.lock().unwrap().present(origin, if bpp32 { 4 } else { 2 }, fb_w, w, h) {
                self.width = ow;
                self.height = oh;
                self.frame = px;
                return;
            }
        }
        // Image que le processeur graphique n'a pas dessinée (le jeu l'a écrite lui-même) : lue en RDRAM.
        self.width = w;
        self.height = h;
        self.frame.clear();
        self.frame.reserve((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let i = y * fb_w + x;
                let px = if bpp32 {
                    let a = (origin + i * 4) as usize & (bus::RDRAM_SIZE - 1);
                    let (r, g, b) = (self.bus.rdram[a], self.bus.rdram[(a + 1) & (bus::RDRAM_SIZE - 1)], self.bus.rdram[(a + 2) & (bus::RDRAM_SIZE - 1)]);
                    0xFF00_0000 | (b as u32) << 16 | (g as u32) << 8 | r as u32
                } else {
                    let a = (origin + i * 2) as usize & (bus::RDRAM_SIZE - 1);
                    let c = u16::from_be_bytes([self.bus.rdram[a], self.bus.rdram[(a + 1) & (bus::RDRAM_SIZE - 1)]]) as u32;
                    let (r, g, b) = ((c >> 11) & 31, (c >> 6) & 31, (c >> 1) & 31);
                    let e = |v: u32| (v << 3) | (v >> 2);
                    0xFF00_0000 | e(b) << 16 | e(g) << 8 | e(r)
                };
                self.frame.push(px);
            }
        }
        self.to_view();
    }

    /// Image faite par le processeur envoyée à l'affichage sur le processeur graphique (s'il y en a un).
    fn to_view(&mut self) {
        if let (Some(v), Some(g)) = (&self.view, &self.gpu) {
            v.upload(&self.frame, self.width, self.height);
            g.lock().unwrap().forget_shown();
        }
    }
}

impl N64 {
    fn run_frame_inner(&mut self, buttons: u32) {
        self.save_code_maybe();
        if let Some(a) = &self.ahead {
            let (later, sweep, fr) = (!a.later.is_empty(), a.sweep_left > 0 || !a.found.is_empty(), self.cpu.cop0[12] & (1 << 26) != 0);
            if later {
                self.explore(None, fr, 1000);
            }
            if sweep {
                self.sweep(fr);
            }
        }
        self.bus.buttons = buttons & 0x3FFF;
        // Stick analogique : directions de la croix en attendant le stick de l'application.
        let axis = |neg: u32, pos: u32| -> i8 {
            if buttons & pos != 0 {
                80
            } else if buttons & neg != 0 {
                -80
            } else {
                0
            }
        };
        self.bus.stick = (axis(1 << 16, 1 << 17), axis(1 << 19, 1 << 18));
        let halflines = (self.bus.vi[6] & 0x3FF).max(if self.bus.pal { 625 } else { 525 });
        let lines = (halflines + 1) / 2;
        let per_line = CPU_HZ / self.fps() / lines as f64;
        for line in 0..lines {
            self.bus.vi_line = line;
            if (line << 1) == (self.bus.vi[3] & 0x3FE) {
                self.bus.raise(bus::MI_VI);
            }
            self.run_cpu(per_line as u64);
            self.run_audio(1.0 / self.fps() / lines as f64);
        }
        self.scan_out();
        self.frames += 1;
        if std::env::var("N64_DUMP_FRAME").ok().and_then(|v| v.parse::<u64>().ok()) == Some(self.frames) {
            for (p, o, ra, k0) in &self.history {
                eprintln!("{p:08X} {o:08X}  ra {ra:08X} a0 {k0:08X}");
            }
        }
    }

}

impl N64 {
    /// Résolution interne : k = 1 (console), 2, 4, 6 ou 8.
    fn set_scale(&mut self, k: u32) {
        let k = k.clamp(1, 8);
        if let Some(w) = &self.rdp_worker {
            w.wait_idle();
        }
        if let Some(g) = &self.gpu {
            let mut g = g.lock().unwrap();
            if g.k != k {
                g.resolve(&mut self.bus.rdram);
                g.set_scale(k);
            }
        }
    }

    /// Processeur graphique créé au démarrage (le dessin du RDP s'y fait toujours).
    fn start_gpu(&mut self, dir: Option<&Path>) {
        match rdp_gpu::GpuRdp::new(1, dir) {
            Ok(g) => {
                let g = std::sync::Arc::new(std::sync::Mutex::new(g));
                self.rdp.gpu = Some(g.clone());
                self.gpu = Some(g);
            }
            Err(e) => self.gpu_error = Some(e),
        }
    }
}

impl Machine for N64 {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: self.width, height: self.height, fps: self.fps(), sample_rate: 44_100 }
    }

    fn set_internal_scale(&mut self, k: u32) {
        self.set_scale(k);
    }

    fn set_smooth_2d(&mut self, mode: u8) {
        self.smooth_2d_pending = Some(mode);
    }

    fn set_texture_relief(&mut self, on: bool) {
        if self.gfx_lights && !on {
            self.gfx_track = None;
            self.gfx_off_pending = true;
        }
        self.gfx_lights = on;
    }

    fn gpu_view(&mut self) -> Option<std::sync::Arc<crate::gpu_view::GpuView>> {
        if let Some(w) = &self.rdp_worker {
            w.wait_idle();
        }
        let v = self.gpu.as_ref()?.lock().unwrap().view();
        self.view = Some(v.clone());
        Some(v)
    }


    fn run_frame(&mut self, buttons: u32) {
        let t0 = std::time::Instant::now();
        self.run_frame_inner(buttons);
        self.t_total += t0.elapsed();
    }

    fn frame(&self) -> &[u32] {
        &self.frame
    }

    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.audio);
    }

    fn save_ram(&self) -> Option<Vec<u8>> {
        let mut v = self.bus.eeprom.clone();
        v.extend_from_slice(&self.bus.sram);
        Some(v)
    }

    fn load_ram(&mut self, data: &[u8]) {
        let e = data.len().min(self.bus.eeprom.len());
        self.bus.eeprom[..e].copy_from_slice(&data[..e]);
        if data.len() > 2048 {
            let s = (data.len() - 2048).min(self.bus.sram.len());
            self.bus.sram[..s].copy_from_slice(&data[2048..2048 + s]);
        }
    }

    fn precompile(&mut self) -> usize {
        0
    }

    fn set_verify(&mut self, on: bool) {
        self.verify = on;
    }

    fn verify_report(&self) -> Vec<String> {
        self.verify_log.clone()
    }

    fn flush(&mut self) {
        if self.bus.save_dirty {
            if let (Some(p), Some(d)) = (self.save_path(), self.save_ram()) {
                if std::fs::write(&p, &d).is_ok() {
                    self.bus.save_dirty = false;
                }
            }
        }
        self.save_code();
        // Programmes du processeur graphique compilés pendant la partie : gardés pour la suivante.
        if let Some(g) = &self.gpu {
            if let Some(w) = &self.rdp_worker {
                w.wait_idle();
            }
            g.lock().unwrap().save_cache();
        }
    }

    fn stats(&self) -> String {
        let gpu = match (&self.gpu, &self.gpu_error) {
            (Some(g), _) => {
                let g = g.lock().unwrap();
                format!("Dessin : {} (×{})", g.name, g.k)
            }
            (None, Some(e)) => format!("Dessin impossible : {e}"),
            _ => String::new(),
        };
        let gpu = if self.gfx_lights { format!("{gpu}
{}", self.gfx_light_stats()) } else { gpu };
        format!(
            "{gpu}
{}
VI {:08X?}
{} ({}, CIC {}) : {} instructions, {} blocs{}, {} tâches du RSP ({} instructions), {} commandes du RDP ; temps {:.2} s dont RSP {:.2} s, RDP {:.2} s ; Status {:08X} PC {:08X}, VI origine {:06X} largeur {} ctrl {:X}, MI {:02X}/{:02X}",
            {
                let c = |i: usize| CALLS[i].load(std::sync::atomic::Ordering::Relaxed);
                let ops: Vec<String> = (0..64)
                    .filter_map(|i| {
                        let n = RUNTIME_OPS[i].load(std::sync::atomic::Ordering::Relaxed);
                        (n > 100_000).then(|| if i >= 48 { format!("COP1 rs {}: {n}", i - 48) } else { format!("op {i}: {n}") })
                    })
                    .collect();
                let vu: Vec<String> = {
                    let mut v: Vec<(u64, usize)> = (0..128).map(|i| (VU_OPS[i].load(std::sync::atomic::Ordering::Relaxed), i)).filter(|x| x.0 > 0).collect();
                    v.sort_by(|a, b| b.0.cmp(&a.0));
                    v.iter().take(16).map(|(n, i)| format!("{}:{}", match i { 0..=63 => format!("V{i}"), 64..=79 => format!("M{}", i - 64), 80..=95 => format!("L{}", i - 80), _ => format!("S{}", i - 96) }, n / 1000)).collect()
                };
                let mut hot: Vec<(&u32, &(u64, u64))> = self.prof_hist.iter().collect();
                hot.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
                if self.dbg_prof {
                    if let Some(a) = &self.ahead {
                        eprintln!("traduits d'avance : {} prêts, {} attendus, {} non prévus, {} trop tard", a.stats[0], a.stats[1], a.stats[2], a.stats[3]);
                    }
                    eprintln!("traductions : {} blocs en {:.2} s, {} repris ; RSP : {} blocs traduits", self.compiled, self.t_compile.as_secs_f64(), self.reused, self.next_rsp_key);
                }
                for (pc, (n, cy)) in hot.iter().take(20) {
                    eprintln!("bloc {pc:08X} : {n} fois, {cy} cycles");
                }
                format!("VU (milliers) {}
blocs : {:.2} s pour {} instructions, RSP {:.2} s en {} blocs ; runtime : {} chargements, {} rangements, {} instructions [{}]", vu.join(" "), self.t_blocks.as_secs_f64(), self.real_instructions, self.t_rsp_blocks.as_secs_f64(), self.rsp_blocks_run, c(0), c(1), c(2), ops.join(", "))
            },
            self.bus.vi,
            self.title(),
            if self.bus.pal { "PAL" } else { "NTSC" },
            self.cic,
            self.instructions,
            self.blocks_run,
            if self.verify { format!(" ({} différences avec l'interpréteur)", self.mismatches) } else { String::new() },
            self.rsp_tasks,
            self.rsp_instructions,
            self.rdp_commands,
            self.t_total.as_secs_f64(),
            self.t_rsp.as_secs_f64(),
            self.t_rdp.as_secs_f64(),
            self.cpu.cop0[12] as u32,
            self.cpu.pc as u32,
            self.bus.vi[1],
            self.bus.vi[2],
            self.bus.vi[0],
            self.bus.mi_intr,
            self.bus.mi_mask
        )
    }
}
