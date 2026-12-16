//! Exécution du code traduit : table des régions, traduction à la demande, cache par jeu (d'après le contenu
//! du code, qui est toujours en RAM), vérification par l'interpréteur.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::cpu::*;
use super::recomp::{self, Mode};
use super::vfpu;
use crate::jit::{hash, Jit};

/// Durée du suivi des drapeaux de FCR31 après un accès (instructions).
const TRACK: i64 = 100_000;

type RegionFn = unsafe extern "C" fn(*mut Cpu, usize);

pub struct Engine {
    pub cpu: Box<Cpu>,
    pub jit: Jit,
    /// Une table par mode de la FPU (normal, arrondi spécial).
    tables: [Vec<usize>; 2],
    /// Entrées posées dans chaque table.
    live: [Vec<u32>; 2],
    /// Code hors de la RAM (VRAM, mémoire rapide).
    other: HashMap<(u32, bool), (usize, u64)>,
    /// Régions déjà traduites, par contenu.
    by_hash: HashMap<(u32, u64), usize>,
    code: HashMap<(u32, u64), Arc<[u8]>>,
    unsaved: usize,
    /// Première et dernière régions pas encore écrites (voir `save_maybe`).
    new_at: Option<(std::time::Instant, std::time::Instant)>,
    dir: Option<PathBuf>,
    tramp: usize,
    /// Instructions restantes avec suivi des drapeaux de FCR31.
    tracking: i64,
    pub verify: bool,
    pub interp: bool,
    pub mismatches: u64,
    pub checked: u64,
    pub report: Vec<String>,
    pub ram_size: u32,
    pub compiled: u64,
    pub translated: u64,
    pub compile_time: f64,
    /// Traduction d'avance (`start_ahead`).
    pub ahead: Option<super::ahead::Ahead>,
}

unsafe extern "C" fn h_load(c: *mut Cpu, a: u32, kind: u32) -> u32 {
    let m = unsafe { &(*c).mem };
    match kind {
        0 => m.r8(a) as i8 as i32 as u32,
        1 => m.r8(a) as u32,
        2 => m.r16(a) as i16 as i32 as u32,
        3 => m.r16(a) as u32,
        _ => m.r32(a),
    }
}
unsafe extern "C" fn h_store(c: *mut Cpu, a: u32, v: u32, kind: u32) {
    let m = unsafe { &(*c).mem };
    match kind {
        0 => m.w8(a, v as u8),
        2 => m.w16(a, v as u16),
        _ => m.w32(a, v),
    }
}
/// Mode vérification : l'ancienne valeur est notée.
unsafe extern "C" fn h_store_log(c: *mut Cpu, a: u32, v: u32, kind: u32) {
    let cpu = unsafe { &mut *c };
    let old = match kind {
        0 => cpu.mem.r8(a) as u32,
        2 => cpu.mem.r16(a) as u32,
        _ => cpu.mem.r32(a),
    };
    cpu.log.push((a, kind, old));
    unsafe { h_store(c, a, v, kind) }
}
unsafe extern "C" fn h_vfpu(c: *mut Cpu, op: u32) {
    vfpu::exec(unsafe { &mut (*c).s }, op);
}
unsafe extern "C" fn h_dot(c: *mut Cpu, op: u32) {
    vfpu::exec_dot(unsafe { &mut (*c).s }, op);
}
unsafe extern "C" fn h_fpu(c: *mut Cpu, kind: u32, a: u32, b: u32) -> u32 {
    let cpu = unsafe { &mut *c };
    let s = &mut cpu.s;
    // helpers[9] : variante avec drapeaux.
    let soft = cpu.helpers[9] != 0;
    let (r, x) = match kind {
        0..=4 if !soft => return fpu_near(kind, a, b),
        0..=4 => fpu_op(kind, a, b, s.fcr31),
        16..=31 => {
            let (r, x) = fpu_cmp(kind - 16, a, b);
            (r as u32, x)
        }
        32..=35 => cvt_w(a, kind - 32),
        36 => cvt_w(a, s.fcr31 & 3),
        40 => cvt_s(a, s.fcr31),
        _ => {
            vfpu::write_mtv(s, a as usize, b);
            return 0;
        }
    };
    if soft {
        fpu_flags(s, x);
    }
    r
}
unsafe extern "C" fn h_div(_c: *mut Cpu, a: u32, b: u32, signed: u32) -> u64 {
    let (l, h) = if signed != 0 { div(a, b) } else { divu(a, b) };
    l as u64 | (h as u64) << 32
}
unsafe extern "C" fn h_quad(c: *mut Cpu, a: u32, write: u32) -> u32 {
    let cpu = unsafe { &mut *c };
    for i in 0..4 {
        let x = a.wrapping_add(4 * i as u32);
        if write != 0 {
            let v = cpu.tmp[i];
            if cpu.helpers[7] != 0 {
                unsafe { h_store_log(c, x, v, 4) }
            } else {
                cpu.mem.w32(x, v);
            }
        } else {
            cpu.tmp[i] = cpu.mem.r32(x);
        }
    }
    0
}
unsafe extern "C" fn h_lvlr(c: *mut Cpu, a: u32, op: u32) -> u32 {
    let cpu = unsafe { &mut *c };
    if cpu.helpers[7] != 0 && op >> 26 == 61 {
        for i in 0..4 {
            let x = (a & !15) + 4 * i;
            let old = cpu.mem.r32(x);
            cpu.log.push((x, 4, old));
        }
    }
    vfpu::load_store_at(&mut cpu.s, &cpu.mem, op, a);
    0
}

impl Engine {
    pub fn new(mem: Mem, dir: Option<&Path>) -> Result<Engine, String> {
        let mut jit = match dir {
            // Mémoire exécutable dans le dossier du jeu (Android).
            Some(d) => {
                let _ = std::fs::create_dir_all(d);
                Jit::new(Some(d), 0)?
            }
            None => Jit::new(None, 0)?,
        };
        let f = recomp::trampoline(&*jit.isa);
        let (t, _) = jit.compile_code(0, f)?;
        let mut cpu = Box::new(Cpu::new(mem));
        cpu.helpers = [
            h_load as *const () as usize,
            h_store as *const () as usize,
            h_vfpu as *const () as usize,
            h_fpu as *const () as usize,
            h_div as *const () as usize,
            h_quad as *const () as usize,
            h_lvlr as *const () as usize,
            0,
            h_dot as *const () as usize,
            0,
        ];
        let words = (mem.ram_size / 4) as usize;
        let mut e = Engine {
            cpu,
            jit,
            tables: [vec![0; words], vec![0; words]],
            live: [Vec::new(), Vec::new()],
            other: HashMap::new(),
            by_hash: HashMap::new(),
            code: HashMap::new(),
            unsaved: 0,
            new_at: None,
            dir: dir.map(Path::to_path_buf),
            tramp: t as usize,
            tracking: 0,
            verify: false,
            interp: false,
            mismatches: 0,
            checked: 0,
            report: Vec::new(),
            ram_size: mem.ram_size,
            compiled: 0,
            translated: 0,
            compile_time: 0.0,
            ahead: None,
        };
        e.load_cache();
        Ok(e)
    }

    /// Régions traduites d'avance par d'autres fils (PSP_AHEAD=0 : non).
    ///
    /// # Safety
    /// La mémoire de la console reste en place tant que ce moteur existe.
    pub unsafe fn start_ahead(&mut self) {
        if std::env::var("PSP_AHEAD").as_deref() != Ok("0") {
            self.ahead = Some(unsafe { super::ahead::Ahead::new(&self.jit.isa, &self.cpu.mem, self.by_hash.keys().copied()) });
        }
    }

    /// Variante où la FPU passe par le runtime : arrondi ou FS de FCR31, ou drapeaux suivis. Le suivi
    /// commence à chaque accès à FCR31 et dure `TRACK` instructions : un programme qui ne lit jamais les
    /// drapeaux ne paie que cela.
    fn soft(&self) -> bool {
        self.tracking > 0 || self.cpu.s.fcr31 & 0x0100_0003 != 0
    }
    fn mode(&self) -> Mode {
        Mode { fpu_soft: self.soft(), verify: self.verify, ram_size: self.ram_size }
    }

    pub fn set_verify(&mut self, on: bool) {
        self.verify = on;
        self.cpu.helpers[1] = if on { h_store_log as *const () as usize } else { h_store as *const () as usize };
        self.cpu.helpers[7] = on as usize;
        self.invalidate_all();
    }

    /// Le code a pu changer partout : les régions sont retrouvées par leur contenu au prochain passage.
    pub fn invalidate_all(&mut self) {
        for t in 0..2 {
            for i in self.live[t].drain(..) {
                self.tables[t][i as usize] = 0;
            }
        }
        self.other.clear();
    }

    /// Plage modifiée (une région est au plus étendue de ±4 Ko autour de son entrée).
    pub fn invalidate(&mut self, addr: u32, len: u32) {
        let a = (addr & 0x3FFF_FFFF).wrapping_sub(RAM_BASE);
        if a >= self.ram_size || len > 0x10_0000 {
            return self.invalidate_all();
        }
        let (lo, hi) = (a.saturating_sub(0x2800), a.saturating_add(len).saturating_add(0x1800));
        for t in 0..2 {
            let table = &mut self.tables[t];
            self.live[t].retain(|&i| {
                if i * 4 >= lo && i * 4 < hi {
                    table[i as usize] = 0;
                    false
                } else {
                    true
                }
            });
        }
        self.other.clear();
    }

    fn translate(&mut self, pc: u32) -> Result<usize, String> {
        let t = std::time::Instant::now();
        let mode = self.mode();
        let region = recomp::discover(&self.cpu.mem, pc, mode);
        let key = (pc, region.hash);
        if let Some(&f) = self.by_hash.get(&key) {
            return Ok(f);
        }
        let ready = match &mut self.ahead {
            Some(a) if !mode.verify => a.take(key, mode.fpu_soft, &region.exits(&self.cpu.mem)),
            _ => None,
        };
        let (f, bytes) = match ready {
            Some(b) => (self.jit.place(&b)?, b),
            None => self.jit.compile_code(0, recomp::build(&*self.jit.isa, &self.cpu.mem, &region, mode))?,
        };
        if !mode.verify {
            self.code.insert(key, bytes.into());
            let now = std::time::Instant::now();
            self.new_at = Some((self.new_at.map_or(now, |t| t.0), now));
            self.unsaved += 1;
        }
        self.compiled += 1;
        self.translated += region.instructions as u64;
        self.by_hash.insert(key, f as usize);
        self.compile_time += t.elapsed().as_secs_f64();
        Ok(f as usize)
    }

    /// Exécute jusqu'à ce que `left` soit épuisé ou qu'un événement se produise.
    pub fn run(&mut self) -> Result<(), String> {
        while self.cpu.left > 0 && self.cpu.event == 0 {
            let pc = self.cpu.s.pc;
            if pc & 3 != 0 || !self.cpu.mem.valid(pc) {
                self.cpu.event = EV_BAD;
                return Ok(());
            }
            if self.interp {
                self.cpu.left -= self.cpu.step() as i32;
                continue;
            }
            if std::mem::take(&mut self.cpu.track) != 0 {
                self.tracking = TRACK;
            }
            let t = self.soft() as usize;
            // Une tranche avec suivi s'arrête avec lui.
            let budget = self.cpu.left;
            let cap = if self.tracking > 0 { (budget as i64).min(self.tracking) as i32 } else { budget };
            self.cpu.left = cap;
            self.cpu.table = self.tables[t].as_mut_ptr();
            self.cpu.helpers[9] = t;
            let i = (pc & 0x3FFF_FFFF).wrapping_sub(RAM_BASE);
            let f = if i < self.ram_size {
                let k = (i / 4) as usize;
                let mut f = self.tables[t][k];
                if f == 0 {
                    f = self.translate(pc)?;
                    self.tables[t][k] = f;
                    self.live[t].push(k as u32);
                }
                f
            } else {
                self.other_region(pc, t)?
            };
            if self.verify {
                self.run_verified(f);
            } else {
                // SAFETY : code produit par le traducteur pour cet état.
                unsafe { std::mem::transmute::<usize, RegionFn>(self.tramp)(&mut *self.cpu, f) }
            }
            let used = cap - self.cpu.left;
            self.cpu.left = budget - used;
            self.tracking = (self.tracking - used as i64).max(0);
        }
        Ok(())
    }

    /// Code hors de la RAM : contenu revérifié à chaque passage.
    fn other_region(&mut self, pc: u32, t: usize) -> Result<usize, String> {
        let h = recomp::discover(&self.cpu.mem, pc, self.mode()).hash;
        if let Some(&(f, g)) = self.other.get(&(pc, t != 0)) {
            if g == h {
                return Ok(f);
            }
        }
        let f = self.translate(pc)?;
        self.other.insert((pc, t != 0), (f, h));
        Ok(f)
    }

    /// Bloc traduit, puis les mêmes instructions par l'interpréteur, et comparaison.
    fn run_verified(&mut self, f: usize) {
        let before = self.cpu.s.clone();
        let (c0_before, c0c_before, ic_before) = (self.cpu.c0, self.cpu.c0c, self.cpu.ic);
        self.cpu.log.clear();
        let left = self.cpu.left;
        unsafe { std::mem::transmute::<usize, RegionFn>(self.tramp)(&mut *self.cpu, f) }
        let mut n = left - self.cpu.left;
        let (after, ev, code) = (self.cpu.s.clone(), self.cpu.event, self.cpu.code);
        let log = std::mem::take(&mut self.cpu.log);
        let rd = |m: &Mem, (a, k, _): &(u32, u32, u32)| match k {
            0 => m.r8(*a) as u32,
            2 => m.r16(*a) as u32,
            _ => m.r32(*a),
        };
        let new: Vec<u32> = log.iter().map(|e| rd(&self.cpu.mem, e)).collect();
        for (a, k, old) in log.iter().rev() {
            match k {
                0 => self.cpu.mem.w8(*a, *old as u8),
                2 => self.cpu.mem.w16(*a, *old as u16),
                _ => self.cpu.mem.w32(*a, *old),
            }
        }
        self.cpu.s = before.clone();
        let (c0, ic, track) = (self.cpu.c0, self.cpu.ic, self.cpu.track);
        self.cpu.c0 = c0_before;
        self.cpu.c0c = c0c_before;
        self.cpu.ic = ic_before;
        self.cpu.cmp = None;
        self.cpu.event = 0;
        while n > 0 && self.cpu.event == 0 {
            // Un saut finit toujours le bloc : son créneau compte, même annulé.
            let branch = is_branch(self.cpu.mem.r32(self.cpu.s.pc));
            self.cpu.step();
            n -= if branch { 2 } else { 1 };
        }
        let flags = self.soft();
        self.checked += 1;
        let mem_ok = log.iter().zip(&new).all(|(e, v)| rd(&self.cpu.mem, e) == *v);
        let d = if !mem_ok { {
            let k = log.iter().zip(&new).position(|(e, v)| rd(&self.cpu.mem, e) != *v).unwrap();
            Some(format!("mémoire {:08x} genre {} : {:08x} au lieu de {:08x} (avant {:08x})", log[k].0, log[k].1, new[k], rd(&self.cpu.mem, &log[k]), log[k].2))
        } } else if c0 != self.cpu.c0 || ic != self.cpu.ic {
            Some("COP0".to_string())
        } else {
            diff(&after, &self.cpu.s, flags)
        };
        self.cpu.track = track;
        if !flags {
            // Sans suivi, l'état garde les drapeaux de la variante rapide (ceux d'avant).
            self.cpu.s.fcr31 = after.fcr31;
        }
        if let Some(d) = d.or_else(|| (ev != self.cpu.event).then(|| "événement".into())) {
            self.mismatches += 1;
            if self.report.len() < 20 {
                let pc = before.pc;
                let ops: Vec<String> = (0..24).map(|i| format!("{:08x}", self.cpu.mem.r32(pc + 4 * i))).collect();
                self.report.push(format!("bloc {pc:08x} : {d} [{}]", ops.join(" ")));
            }
        }
        self.cpu.code = code;
        self.cpu.event = ev;
    }

    // --- Cache ---

    fn cache_file(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(format!("psp-{}.bin", std::env::consts::ARCH)))
    }
    fn version() -> u64 {
        hash(include_str!("recomp.rs").as_bytes()) ^ hash(include_str!("cpu.rs").as_bytes()).rotate_left(1) ^ hash(include_str!("vfpu.rs").as_bytes()).rotate_left(2)
    }
    fn load_cache(&mut self) {
        let Some(p) = self.cache_file() else { return };
        let Ok(d) = std::fs::read(p) else { return };
        if d.len() < 8 || d[..8] != Self::version().to_le_bytes() {
            return;
        }
        let mut at = 8;
        while at + 16 <= d.len() {
            let pc = u32::from_le_bytes(d[at..at + 4].try_into().unwrap());
            let h = u64::from_le_bytes(d[at + 4..at + 12].try_into().unwrap());
            let n = u32::from_le_bytes(d[at + 12..at + 16].try_into().unwrap()) as usize;
            at += 16;
            if at + n > d.len() {
                break;
            }
            if let Ok(f) = self.jit.place(&d[at..at + n]) {
                self.by_hash.insert((pc, h), f as usize);
                self.code.insert((pc, h), d[at..at + n].into());
            }
            at += n;
        }
    }
    pub fn save_cache(&mut self) {
        let Some(p) = self.cache_file() else { return };
        if self.unsaved == 0 {
            return;
        }
        self.new_at = None;
        if write_code(&p, "tmp", &self.code) {
            self.unsaved = 0;
        }
    }

    /// Code écrit aussi en cours de partie, par un autre fil (3 s sans région nouvelle, 30 s au plus) : un arrêt
    /// brutal le perdait.
    pub fn save_maybe(&mut self) {
        let Some((first, last)) = self.new_at else { return };
        if last.elapsed().as_secs() < 3 && first.elapsed().as_secs() < 30 {
            return;
        }
        self.new_at = None;
        let Some(p) = self.cache_file() else { return };
        // (Le code est partagé, pas recopié.) `unsaved` reste : la sortie du jeu l'écrit encore si ceci échoue.
        let code = self.code.clone();
        let _ = std::thread::Builder::new().name("cache code".into()).spawn(move || write_code(&p, "tmp2", &code));
    }
    pub fn blocks(&self) -> usize {
        self.by_hash.len()
    }
}

fn write_code(p: &Path, ext: &str, code: &HashMap<(u32, u64), Arc<[u8]>>) -> bool {
    let mut out = Engine::version().to_le_bytes().to_vec();
    for ((pc, h), b) in code {
        out.extend_from_slice(&pc.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }
    let tmp = p.with_extension(ext);
    std::fs::write(&tmp, out).is_ok() && std::fs::rename(&tmp, p).is_ok()
}

/// Première différence entre deux états, bit à bit. `flags` : drapeaux et cause de FCR31 compris (ils ne sont
/// tenus à jour que dans la variante qui les suit).
fn diff(a: &Regs, b: &Regs, flags: bool) -> Option<String> {
    for i in 0..32 {
        if a.r[i] != b.r[i] {
            return Some(format!("r{i} {:08x} au lieu de {:08x}", a.r[i], b.r[i]));
        }
        if a.f[i] != b.f[i] {
            return Some(format!("f{i} {:08x} au lieu de {:08x}", a.f[i], b.f[i]));
        }
    }
    for i in 0..128 {
        if a.v[i] != b.v[i] {
            return Some(format!("v{i} {:08x} au lieu de {:08x}", a.v[i], b.v[i]));
        }
    }
    for i in 0..16 {
        if a.vc[i] != b.vc[i] {
            return Some(format!("vc{i} {:08x} au lieu de {:08x}", a.vc[i], b.vc[i]));
        }
    }
    let m = if flags { u32::MAX } else { !0x1_F07C };
    for (n, x, y) in [("hi", a.hi, b.hi), ("lo", a.lo, b.lo), ("pc", a.pc, b.pc), ("fcr31", a.fcr31 & m, b.fcr31 & m), ("fcond", a.fcond, b.fcond), ("ll", a.ll, b.ll), ("pfx", a.pfx, b.pfx)] {
        if x != y {
            return Some(format!("{n} {x:08x} au lieu de {y:08x}"));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
        fn pick(&mut self, l: &[u32]) -> u32 {
            l[self.below(l.len() as u32) as usize]
        }
    }

    /// Instruction au hasard ; r4 (adresse) et r31 (retour) ne sont jamais écrits.
    fn random_op(r: &mut Rng, kind: u32) -> u32 {
        let g = |r: &mut Rng| match r.below(31) {
            4 | 28 => 5,
            v => v,
        };
        let f = |r: &mut Rng| r.below(32);
        let off = |r: &mut Rng| r.below(256).wrapping_sub(128) & 0xFFFF;
        match kind {
            0 => {
                let k = r.pick(&[0, 2, 3, 4, 6, 7, 10, 11, 16, 17, 18, 19, 22, 23, 24, 25, 26, 27, 28, 29, 32, 33, 34, 35, 36, 37, 38, 39, 42, 43, 44, 45, 46, 47]);
                f(r) << 21 | f(r) << 16 | g(r) << 11 | f(r) << 6 | k
            }
            1 => (8 + r.below(8)) << 26 | f(r) << 21 | g(r) << 16 | r.next() & 0xFFFF,
            2 if r.below(6) == 0 => match r.below(4) {
                // COP0, mfic
                0 => 16 << 26 | r.pick(&[0, 2, 4, 6]) << 21 | g(r) << 16 | f(r) << 11,
                1 => 28 << 26 | g(r) << 16 | 36,
                _ => 16 << 26 | r.pick(&[0, 4]) << 21 | g(r) << 16 | r.pick(&[12, 14, 30]) << 11,
            },
            2 => 31 << 26 | f(r) << 21 | g(r) << 16 | g(r) << 11 | f(r) << 6 | r.pick(&[0, 4, 32]),
            3 => {
                let k = r.pick(&[32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 46, 48, 56, 49, 57, 50, 58]);
                let t = if matches!(k, 49 | 57 | 50 | 58) { f(r) } else { g(r) };
                k << 26 | 4 << 21 | t << 16 | off(r)
            }
            4 => {
                let k = r.pick(&[54, 62, 53, 61]);
                let o = if k & 1 == 0 { off(r) & 0xFFF0 | r.below(2) } else { off(r) & 0xFFFC | r.below(4) };
                k << 26 | 4 << 21 | f(r) << 16 | o
            }
            5 => {
                let k = r.pick(&[0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 36, 48, 49, 50, 51, 52, 53, 54, 55, 56, 60, 63]);
                17 << 26 | 16 << 21 | f(r) << 16 | f(r) << 11 | f(r) << 6 | k
            }
            6 | 11 => {
                // 11 : avec lecture et écriture de FCR31.
                let (s, t) = (if kind == 11 { r.pick(&[2, 2, 6]) } else { r.pick(&[0, 4, 20]) }, g(r));
                17 << 26 | s << 21 | t << 16 | if s == 2 || s == 6 { 31 } else { f(r) } << 11 | f(r) << 6 | if s == 20 { 32 } else { 0 }
            }
            7 => {
                // mfv, mtv (registres et contrôle sauf les préfixes)
                let i = if r.below(4) == 0 { 131 + r.below(13) } else { r.below(128) };
                18 << 26 | r.pick(&[3, 7]) << 21 | g(r) << 16 | i
            }
            8 => r.pick(&[24, 25, 27]) << 26 | r.next() & 0x03FF_FFFF,
            9 => match r.below(6) {
                0 | 1 => 52 << 26 | r.pick(&[0, 1, 2, 3, 16, 17, 18, 19, 20, 21, 24]) << 21 | r.next() & 0x1F_FFFF,
                2..=4 => 60 << 26 | r.pick(&[0, 4, 8, 12, 16, 20, 28, 29]) << 21 | r.next() & 0x7F_FFFF,
                _ => 55 << 26 | (6 + r.below(2)) << 23 | r.next() & 0x7F_FFFF,
            },
            _ => 55 << 26 | r.below(6) << 23 | r.next() & 0xF_FFFF,
        }
    }

    /// Blocs d'instructions au hasard : traduits (une région, avec ses branchements) et interprétés.
    fn run_random(seed: u64, rounds: u32, kinds: &[u32], specials: bool, track: bool) {
        let mut ram = vec![0u8; 0x20_0000 + 64];
        let mut vram = vec![0u8; VRAM_SIZE as usize + 64];
        let mut scratch = vec![0u8; SCRATCH_SIZE as usize + 64];
        let mem = Mem { ram: ram.as_mut_ptr(), vram: vram.as_mut_ptr(), scratch: scratch.as_mut_ptr(), ram_size: 0x20_0000, pad: 0, watch: std::ptr::null() };
        let mut e = Engine::new(mem, None).unwrap();
        set_fp_mode(FP_JIT);
        let mut r = Rng(seed);
        for round in 0..rounds {
            let base = RAM_BASE + 0x1000 + (round % 256) * 0x1000;
            let n = 1 + r.below(24);
            let mut words = Vec::new();
            let ops: Vec<u32> = (0..n)
                .map(|_| {
                    let k = r.pick(kinds);
                    random_op(&mut r, k)
                })
                .collect();
            // Un branchement conditionnel en avant par bloc, une fois sur deux.
            let br = r.below(2 * n);
            let branch = |r: &mut Rng, skip: u32| {
                skip | match r.below(10) {
                    8 => return 3 << 26 | (RAM_BASE + 0x100) >> 2,
                    9 => return 28 << 21 | 8 | r.pick(&[0, 31 << 11 | 1]),
                    0 => 4 << 26 | r.below(32) << 21 | r.below(32) << 16,
                    1 => 5 << 26 | r.below(32) << 21 | r.below(32) << 16,
                    2 => (20 + r.below(4)) << 26 | r.below(32) << 21,
                    3 => 1 << 26 | r.below(32) << 21 | r.pick(&[0, 1, 2, 3, 16, 17, 18, 19]) << 16,
                    4 => 17 << 26 | 8 << 21 | r.below(4) << 16,
                    5 => 18 << 26 | 8 << 21 | r.below(32) << 16,
                    6 => r.pick(&[4, 20]) << 26,
                    _ => r.pick(&[1]) << 26 | r.pick(&[1, 17]) << 16,
                }
            };
            let mut linked = false;
            for (i, &op) in ops.iter().enumerate() {
                if i as u32 == br && kinds.contains(&0) {
                    // Parfois une comparaison juste avant (son résultat n'est pas encore visible).
                    if r.below(3) == 0 {
                        words.push(17 << 26 | 16 << 21 | r.below(32) << 16 | r.below(32) << 11 | 48 + r.below(16));
                    }
                    let skip = r.below(n - br) + 1;
                    let b = branch(&mut r, skip);
                    words.push(b);
                    if r.below(4) == 0 {
                        // Un saut dans le créneau du premier.
                        let to = RAM_BASE + 0x100;
                        let skip = r.below(n - br) + 1;
                        let d = match r.below(6) {
                            0 => 2 << 26 | to >> 2,
                            1 => 3 << 26 | to >> 2,
                            2 => 28 << 21 | 8,
                            3 => 28 << 21 | 31 << 11 | 9,
                            _ => branch(&mut r, skip),
                        };
                        words.push(d);
                    }
                    linked = true;
                }
                words.push(op);
            }
            // Le retour par r28 : r31 a pu être changé par un saut avec lien.
            if r.below(8) == 0 && kinds.contains(&0) {
                words.push(0x4200_0018);
            }
            let _ = linked;
            words.push(28 << 21 | 8);
            words.push(0);
            for (i, w) in words.iter().enumerate() {
                mem.w32(base + 4 * i as u32, *w);
            }
            let val = |r: &mut Rng| match r.below(16) {
                0 | 14 if specials => r.pick(&[0u32, 0x8000_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x7F80_0001, 0xFFBF_FFFF, 0x0000_1234, 0x8040_0000, 0x0080_0000, 0x80FF_FFFF, 0x7F7F_FFFF, 0xFFFF_FFFF]),
                // Petits exposants et grands : débordements et résultats dénormalisés.
                15 if specials => r.next() & 0x807F_FFFF | r.pick(&[1, 2, 24, 25, 26, 60, 63, 64, 190, 252, 253, 254]) << 23,
                1 => r.below(4),
                2..=11 => ((r.below(4000) as f32 - 2000.0) / 64.0).to_bits(),
                12 => (r.below(4000) as f32 / 1234.5).to_bits(),
                _ if specials => r.next(),
                _ => (r.below(1000) as f32 * 1e3).to_bits(),
            };
            let mut s = Regs::new();
            for i in 1..32 {
                s.r[i] = if r.below(3) == 0 && specials { r.next() } else { val(&mut r) };
            }
            for i in 0..32 {
                s.f[i] = val(&mut r);
            }
            for i in 0..128 {
                s.v[i] = val(&mut r);
            }
            s.hi = r.next();
            s.lo = r.next();
            s.fcond = r.below(2);
            s.vc[3] = r.below(64);
            s.fcr31 = if specials && r.below(4) == 0 { r.pick(&[1, 2, 3, 0x0100_0000, 0x0100_0003]) } else { 0 };
            let data = r.pick(&[SCRATCH_BASE + 0x1000, VRAM_BASE + 0x1000, RAM_BASE + 0x18_0000]);
            s.r[4] = data;
            s.r[31] = RAM_BASE + 0x100;
            s.r[28] = RAM_BASE + 0x100;
            e.cpu.c0 = [0; 32];
            e.cpu.c0[14] = RAM_BASE + 0x100;
            e.cpu.c0[30] = RAM_BASE + 0x100;
            e.cpu.c0[12] = r.pick(&[2, 4, 6]);
            let (c0, c0c) = (e.cpu.c0, e.cpu.c0c);
            e.tracking = if track { i64::MAX / 4 } else { 0 };
            e.cpu.track = 0;
            s.pc = base;
            let fill: Vec<u8> = if specials { (0..0x200).map(|_| r.next() as u8).collect() } else { (0..0x80).flat_map(|_| val(&mut r).to_le_bytes()).collect() };
            mem.write(data - 0x100, &fill);
            e.invalidate_all();
            e.cpu.s = s.clone();
            e.cpu.event = 0;
            mem.w32(RAM_BASE + 0x100, 0x0000_000C);
            e.cpu.left = 1000;
            e.run().unwrap();
            let after = e.cpu.s.clone();
            let (c1, i1) = (e.cpu.c0, e.cpu.ic);
            e.cpu.c0 = c0;
            e.cpu.c0c = c0c;
            e.cpu.cmp = None;
            let m1 = mem.slice(data - 0x100, 0x200).to_vec();
            mem.write(data - 0x100, &fill);
            e.cpu.s = s.clone();
            e.cpu.event = 0;
            let mut guard = 0;
            while e.cpu.event == 0 && guard < 1000 && e.cpu.s.pc & 3 == 0 && mem.valid(e.cpu.s.pc) {
                e.cpu.step();
                guard += 1;
            }
            let m2 = mem.slice(data - 0x100, 0x200).to_vec();
            let listing = || words.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ");
            assert!(c1 == e.cpu.c0 && i1 == e.cpu.ic, "tour {round} : COP0\n{}", listing());
            if let Some(d) = diff(&after, &e.cpu.s, track) {
                panic!("suivi {track} {kinds:?} tour {round} : {d}\n{}", listing());
            }
            for i in (0..0x200).step_by(4) {
                let w = |m: &[u8]| u32::from_le_bytes(m[i..i + 4].try_into().unwrap());
                let (a, b) = (w(&m1), w(&m2));
                assert!(a == b, "tour {round} : mémoire +{i:x} {a:08x} {b:08x}\n{}", listing());
            }
        }
    }

    #[test]
    fn traduit_contre_interprete() {
        let groups = [&[0u32, 1, 2][..], &[0, 1, 2, 3], &[3, 4], &[0, 5, 6], &[7, 8], &[4, 8], &[9], &[8, 9, 10], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]];
        for seed in 1..5 {
            for (k, kinds) in groups.iter().enumerate() {
                for specials in [true, false] {
                    run_random(0x9E37_79B9 * seed + k as u64, 1200, kinds, specials, false);
                }
            }
            // Drapeaux de FCR31 suivis : comparés eux aussi, et lus par le programme.
            for kinds in [&[5u32, 6, 11][..], &[0, 5, 6, 11, 8]] {
                run_random(0x1234_5677 * seed + kinds.len() as u64, 1500, kinds, true, true);
            }
        }
    }

    /// Valeurs limites : chaque opération flottante sur toutes les paires, traduite et interprétée.
    #[test]
    fn valeurs_limites() {
        let mut ram = vec![0u8; 0x20_0000 + 64];
        let mem = Mem { ram: ram.as_mut_ptr(), vram: std::ptr::null_mut(), scratch: std::ptr::null_mut(), ram_size: 0x20_0000, pad: 0, watch: std::ptr::null() };
        let mut e = Engine::new(mem, None).unwrap();
        set_fp_mode(FP_JIT);
        let mut vals: Vec<u32> = Vec::new();
        for v in [0u32, 1, 0x7F_FFFF, 0x40_0000, 0x80_0000, 0x80_0001, 0xFF_FFFF, 0x3F80_0000, 0x3F80_0001, 0x3F7F_FFFF, 0x3F00_0000, 0x3F00_0001, 0x4B80_0001, 0x7F7F_FFFF, 0x7F80_0000, 0x7F80_0001, 0x7FBF_FFFF, 0x7FC0_0000, 0x7FFF_FFFF] {
            vals.extend([v, v | 0x8000_0000]);
        }
        let mut pairs: Vec<(u32, u32)> = vals.iter().flat_map(|&a| vals.iter().map(move |&b| (a, b))).collect();
        let mut r = Rng(42);
        // Produits et quotients autour du plus petit normalisé, et tous les exposants.
        for _ in 0..4000 {
            let x = 0x0080_0000 | r.next() & 0x7F_FFFF | r.below(60) << 23;
            let y = (2f64.powi(-126) / f32::from_bits(x) as f64) as f32;
            let k = r.below(3);
            pairs.push((x, y.to_bits() + k - 1));
            pairs.push((x, ((f32::from_bits(x) as f64 / 2f64.powi(-126)) as f32).to_bits() + k - 1));
        }
        for ex in 0..256u32 {
            for m in [0, 1, 0x7F_FFFF, 0x2A_AAAA, r.next() & 0x7F_FFFF] {
                for sg in [0, 0x8000_0000] {
                    pairs.push((sg | ex << 23 | m, r.next()));
                    pairs.push((r.next(), sg | ex << 23 | m));
                }
            }
        }
        // Opérandes : f1 et f2, S000/S010 en .s, C000 et C010 en .q ; résultats f3 et colonne 2.
        let mut ops: Vec<u32> = Vec::new();
        for k in [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 36] {
            ops.push(17 << 26 | 16 << 21 | 2 << 16 | 1 << 11 | 3 << 6 | k);
        }
        for c in 48..64 {
            ops.push(17 << 26 | 16 << 21 | 2 << 16 | 1 << 11 | c);
        }
        for q in [0u32, 0x8080] {
            for hi in [0x6000_0000u32, 0x6080_0000, 0x6380_0000, 0x6400_0000, 0x6480_0000, 0x6500_0000, 0x6D00_0000, 0x6D80_0000, 0x6E80_0000, 0x6F00_0000, 0x6F80_0000] {
                ops.push(hi | q | 1 << 16 | 2);
            }
            for c in 0..16 {
                ops.push(0x6C00_0000 | q | 1 << 16 | c);
            }
            for k in [0u32, 1, 2, 4, 5, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 28] {
                ops.push(0xD000_0000 | k << 16 | q | 2);
            }
            for k in [0xD204_0000u32, 0xD224_0000, 0xD244_0000, 0xD264_0000, 0xD285_0000, 0xD046_0000, 0xD047_0000, 0xD04A_0000, 0xD044_0000] {
                ops.push(k | q | 2);
            }
        }
        for (n, &op) in ops.iter().enumerate() {
            let at = RAM_BASE + 0x1000 + n as u32 * 64;
            mem.w32(at, op);
            mem.w32(at + 4, 0x03E0_0008);
            mem.w32(at + 8, 0);
            for &(a, b) in &pairs {
                let mut s = Regs::new();
                s.fcr31 = 0;
                s.f[1] = a;
                s.f[2] = b;
                for i in 0..4 {
                    s.v[i] = a;
                    s.v[4 + i] = b;
                    s.v[8 + i] = 0x4242_0000;
                }
                s.r[31] = RAM_BASE + 0x100;
                s.pc = at;
                mem.w32(RAM_BASE + 0x100, 0xC);
                e.cpu.s = s.clone();
                e.cpu.event = 0;
                e.cpu.left = 100;
                e.run().unwrap();
                let after = e.cpu.s.clone();
                e.cpu.s = s;
                e.cpu.event = 0;
                for _ in 0..3 {
                    e.cpu.step();
                }
                if let Some(d) = diff(&after, &e.cpu.s, false) {
                    panic!("{op:08x} de {a:08x}, {b:08x} : {d}");
                }
            }
        }
    }

    /// Le code ARM64 se compile aussi, sans relocalisation (non exécuté ici).
    #[test]
    fn compile_aarch64() {
        use cranelift_codegen::settings::{self, Configurable};
        let mut f = settings::builder();
        f.set("opt_level", "speed").unwrap();
        f.set("preserve_frame_pointers", "true").unwrap();
        let isa = cranelift_codegen::isa::lookup_by_name("aarch64-unknown-linux-gnu").unwrap().finish(settings::Flags::new(f)).unwrap();
        let mut ram = vec![0u8; 0x20_0000 + 64];
        let mem = Mem { ram: ram.as_mut_ptr(), vram: std::ptr::null_mut(), scratch: std::ptr::null_mut(), ram_size: 0x20_0000, pad: 0, watch: std::ptr::null() };
        let mut r = Rng(99);
        for i in 0..6000 {
            let at = RAM_BASE + 0x1000;
            for k in 0..24 {
                let kind = r.below(12);
                mem.w32(at + 4 * k, random_op(&mut r, kind));
            }
            mem.w32(at + 96, 0x03E0_0008);
            mem.w32(at + 100, 0);
            let mode = Mode { fpu_soft: i % 4 == 0, verify: i % 5 == 0, ram_size: 0x20_0000 };
            let region = recomp::discover(&mem, at, mode);
            let func = recomp::build(&*isa, &mem, &region, mode);
            let mut c = cranelift_codegen::Context::for_function(func);
            let code = c.compile(&*isa, &mut Default::default()).unwrap_or_else(|e| panic!("{:?}", e.inner));
            assert!(code.buffer.relocs().is_empty());
        }
    }

    /// Produits scalaires : la version rapide contre la définition entière.
    #[test]
    fn produits_scalaires() {
        set_fp_mode(FP_JIT);
        let mut r = Rng(77);
        for _ in 0..2_000_000 {
            let mut g = || match r.below(6) {
                0 => r.next(),
                1 => r.pick(&[0, 0x8000_0000, 0x7F80_0000, 0x7FC0_0000, 0x0000_1234, 0x0080_0000, 0x7F7F_FFFF, 0x3F80_0000]),
                2 => r.next() & 0x807F_FFFF | (110 + r.below(34)) << 23,
                3 => r.next() & 0x807F_FFFF | (1 + r.below(75)) << 23,
                _ => ((r.below(4000) as f32 - 2000.0) / 64.0).to_bits(),
            };
            let a = [g(), g(), g(), g()];
            let b = [g(), g(), g(), g()];
            assert_eq!(vfpu::dot_fast(&a, &b, 4), vfpu::dot(&a, &b), "{a:08x?} {b:08x?}");
        }
    }

    /// Code changé sans vider le cache d'instructions : l'ancien continue, jamais d'état incohérent ; puis le
    /// nouveau après l'opération sur le cache. Le nouveau code peut être n'importe quoi.
    #[test]
    fn code_modifie() {
        let mut ram = vec![0u8; 0x20_0000 + 64];
        let mut vram = vec![0u8; VRAM_SIZE as usize + 64];
        let mut scratch = vec![0u8; SCRATCH_SIZE as usize + 64];
        let mem = Mem { ram: ram.as_mut_ptr(), vram: vram.as_mut_ptr(), scratch: scratch.as_mut_ptr(), ram_size: 0x20_0000, pad: 0, watch: std::ptr::null() };
        let mut e = Engine::new(mem, None).unwrap();
        set_fp_mode(FP_JIT);
        let f = RAM_BASE + 0x1000;
        let go = |e: &mut Engine| {
            e.cpu.s = Regs::new();
            e.cpu.s.r[31] = RAM_BASE + 0x100;
            e.cpu.s.pc = f;
            e.cpu.event = 0;
            e.cpu.left = 10_000;
            e.run().unwrap();
            e.cpu.s.r[2]
        };
        mem.w32(RAM_BASE + 0x100, 0xC);
        mem.w32(f, 9 << 26 | 2 << 16 | 1);
        mem.w32(f + 4, 0x03E0_0008);
        mem.w32(f + 8, 0);
        assert_eq!(go(&mut e), 1);
        mem.w32(f, 9 << 26 | 2 << 16 | 2);
        // Bien d'autres régions entre-temps (la console aurait remplacé la ligne de cache).
        for i in 0..2000 {
            let a = RAM_BASE + 0x10_0000 + i * 64;
            mem.w32(a, 0x03E0_0008);
            mem.w32(a + 4, 0);
            e.cpu.s.r[31] = RAM_BASE + 0x100;
            e.cpu.s.pc = a;
            e.cpu.event = 0;
            e.cpu.left = 100;
            e.run().unwrap();
        }
        assert_eq!(go(&mut e), 1, "sans invalidation, l'ancien code reste");
        e.invalidate(f, 4);
        assert_eq!(go(&mut e), 2);
        // Le programme se réécrit lui-même au hasard, avec et sans invalidation : jamais de plantage.
        let mut r = Rng(5);
        for i in 0..3000 {
            for k in 0..16 {
                mem.w32(f + 4 * k, r.next());
            }
            if i % 3 == 0 {
                e.invalidate(f, 64);
            }
            go(&mut e);
        }
    }

    /// Un bloc qui écrit dans ses propres instructions, déjà traduites, puis s'exécute de nouveau.
    #[test]
    fn code_qui_se_reecrit() {
        let mut ram = vec![0u8; 0x20_0000 + 64];
        let mut vram = vec![0u8; VRAM_SIZE as usize + 64];
        let mut scratch = vec![0u8; SCRATCH_SIZE as usize + 64];
        let mem = Mem { ram: ram.as_mut_ptr(), vram: vram.as_mut_ptr(), scratch: scratch.as_mut_ptr(), ram_size: 0x20_0000, pad: 0, watch: std::ptr::null() };
        let mut e = Engine::new(mem, None).unwrap();
        set_fp_mode(FP_JIT);
        let f = RAM_BASE + 0x1000;
        // addiu r2,r2,1 ; sw r5,0(r4) ; addiu r3,r3,-1 ; bgtz r3,f ; nop ; cache 8,0(r4) ; addiu r2,r2,1 ; syscall
        let code = [0x2442_0001, 0xAC85_0000, 0x2463_FFFF, 7 << 26 | 3 << 21 | 0xFFFC, 0, 47 << 26 | 4 << 21 | 8 << 16, 0x2442_0001, 0xC];
        for (i, w) in code.iter().enumerate() {
            mem.w32(f + 4 * i as u32, *w);
        }
        e.cpu.s = Regs::new();
        e.cpu.s.r[2..6].copy_from_slice(&[0, 3, f, 0x2442_0064]);
        e.cpu.s.pc = f;
        e.cpu.left = 1000;
        e.run().unwrap();
        // L'opération sur le cache rend la main ; trois passages de l'ancien code.
        assert_eq!((e.cpu.event, e.cpu.s.r[2]), (EV_SYSCALL, 3));
        e.invalidate_all();
        e.cpu.event = 0;
        e.cpu.s.pc = f;
        e.cpu.s.r[3] = 1;
        e.run().unwrap();
        assert_eq!(e.cpu.s.r[2], 103);
    }
}
