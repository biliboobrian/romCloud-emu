//! Fonctions exportées par le noyau, par numéro.
use super::crypto;
use super::fs::{self, OpenErr, Volume, Want};
use super::kernel::*;
use crate::x86::{EAX, ECX, EDX, ESP};

/// Heure de démarrage (unités de 100 ns depuis 1601) : 30 décembre 2003, pour des exécutions identiques.
pub const BOOT_TIME: u64 = 127_172_160_000_000_000;

pub fn name(ord: u32) -> &'static str {
    super::names::NAMES.get(ord as usize).copied().filter(|n| !n.is_empty()).unwrap_or("?")
}

/// Données exportées : (numéro, décalage dans la page du noyau).
pub const DATA: &[(u32, u32)] = &[
    (16, 0x400),
    (22, 0x420),
    (30, 0x440),
    (31, 0x460),
    (40, 0x100),
    (41, 0x110),
    (42, 0x130),
    (64, 0x500),
    (70, 0x520),
    (71, 0x4A0),
    (88, 0x150),
    (89, 0x154),
    (102, 0x1C0),
    (120, 0x160),
    (154, 0x170),
    (156, 0x180),
    (157, 0x184),
    (162, 0x190),
    (164, 0x1B0),
    (240, 0x4E0),
    (245, 0x1B4),
    (249, 0x4C0),
    (259, 0x480),
    (321, 0x200),
    (322, 0x220),
    (323, 0x230),
    (324, 0x240),
    (325, 0x250),
    (326, 0x260),
    (353, 0x270),
    (354, 0x280),
    (355, 0x1000),
    (356, 0x380),
    (357, 0x3A0),
];

impl Sys<'_> {
    /// Remplit les données exportées.
    pub fn init_data(&mut self, image_path: &str) {
        let d = KDATA;
        for (k, tag) in [(0, 0x6576_4565u32), (1, 0x6174_754D), (2, 0x616D_6553), (3, 0x656D_6954), (4, 0x6572_6854), (5, 0x656C_6946), (6, 0x626D_7953), (7, 0x6572_6944), (8, 0x706D_6F43), (9, 0x6976_6544)] {
            let t = d + 0x400 + 0x20 * k;
            self.w32(t + 24, tag);
        }
        self.w32(d + 0x100, 3); // partitions de cache
        self.w32(d + 0x154, 1); // pas de débogueur
        self.w32(d + 0x184, 10_000); // KeTimeIncrement : 1 ms
        for (k, v) in [1u32, 0, 5838, 1].iter().enumerate() {
            self.w16(d + 0x240 + 2 * k as u32, *v);
        }
        // XboxHardwareInfo : drapeaux, versions de la carte graphique et du pont.
        self.w32(d + 0x220, 0x20);
        self.w8(d + 0x224, 0xD2);
        self.w8(d + 0x225, 0xA2);
        self.w8(d + 0x226, 0xA1);
        // XeImageFileName.
        let b = d + 0x300;
        self.cpu.mem.put_bytes(b, image_path.as_bytes());
        self.w16(d + 0x260, image_path.len() as u32);
        self.w16(d + 0x262, image_path.len() as u32 + 1);
        self.w32(d + 0x264, b);
        self.w32(d + 0x380, 0); // mode vidéo du démarrage
    }
    /// Horloges exportées.
    pub fn update_clock(&mut self) {
        let now = now100(self.cpu);
        let d = KDATA;
        self.w32(d + 0x180, (now / 10_000) as u32);
        for (o, t) in [(0x160, now), (0x170, BOOT_TIME + now)] {
            self.w32(d + o + 8, (t >> 32) as u32);
            self.w32(d + o, t as u32);
            self.w32(d + o + 4, (t >> 32) as u32);
        }
    }

    // --- Fichiers ---
    /// Chemin complet (liens résolus) → volume et chemin dans le volume.
    pub fn resolve(&mut self, root: u32, name: &str) -> Option<(Volume, String)> {
        if root != 0 && root != 0xFFFF_FFFD && root != 0xFFFF_FFFC {
            let o = self.by_handle(root)?;
            if let Some(f) = self.k.files.get(&o) {
                let p = format!("{}\\{}", f.path, name);
                return Some((f.volume.clone(), p));
            }
        }
        let mut path = name.replace('/', "\\");
        if root == 0xFFFF_FFFD || (!path.starts_with('\\') && path.get(1..2) == Some(":")) {
            path = format!("\\??\\{path}");
        }
        for _ in 0..16 {
            let low = path.to_ascii_lowercase();
            // Lien symbolique le plus long en tête du chemin.
            let hit = self.k.links.iter().filter(|(k, _)| low.strip_prefix(k.as_str()).is_some_and(|r| r.is_empty() || r.starts_with('\\'))).max_by_key(|(k, _)| k.len()).map(|(k, v)| (k.len(), v.clone()));
            match hit {
                Some((n, t)) => path = format!("{}{}", t.trim_end_matches('\\'), &path[n..]),
                None => break,
            }
        }
        let low = path.to_ascii_lowercase();
        let hit = self.k.volumes.iter().filter(|(k, _)| low.strip_prefix(k.as_str()).is_some_and(|r| r.is_empty() || r.starts_with('\\'))).max_by_key(|(k, _)| k.len());
        hit.map(|(k, v)| (v.clone(), path[k.len()..].to_string()))
    }
    /// Ouvre ou crée : (état, poignée, information).
    fn open_file(&mut self, oa: u32, disp: u32, options: u32) -> (u32, u32, u32) {
        let (root, name) = self.oa_name(oa);
        let Some((vol, path)) = self.resolve(root, &name) else {
            if self.k.trace {
                eprintln!("fichier introuvable : {name}");
            }
            return (STATUS_OBJECT_PATH_NOT_FOUND, 0, 0);
        };
        let want = Want { create: matches!(disp, 0 | 2 | 3 | 5), must_create: disp == 2, truncate: matches!(disp, 0 | 4 | 5), dir: options & 1 != 0, file: options & 0x40 != 0 };
        if self.k.trace {
            eprintln!("ouverture : {name} → {path} ({disp}, {options:x})");
        }
        match vol.open(&path, want) {
            Ok((node, dir, created)) => {
                let o = self.object(Kind::File, 0x60, None);
                self.init_header(o + 0x38, T_NOTIF_EVENT, 4, 1);
                self.k.files.insert(o, FileState { volume: vol, path: path.trim_end_matches('\\').to_string(), node, dir, pos: 0, list: None, delete: options & 0x1000 != 0 });
                let h = self.handle(o);
                (STATUS_SUCCESS, h, if created { 2 } else if want.truncate { 3 } else { 1 })
            }
            Err(e) => {
                let s = match e {
                    OpenErr::NotFound => STATUS_OBJECT_NAME_NOT_FOUND,
                    OpenErr::PathNotFound => STATUS_OBJECT_PATH_NOT_FOUND,
                    OpenErr::Collision => STATUS_OBJECT_NAME_COLLISION,
                    OpenErr::IsDir => STATUS_FILE_IS_A_DIRECTORY,
                    OpenErr::NotDir => STATUS_NOT_A_DIRECTORY,
                    OpenErr::Denied => STATUS_ACCESS_DENIED,
                };
                (s, 0, 0)
            }
        }
    }
    fn iosb(&mut self, a: u32, status: u32, info: u32) {
        if a != 0 {
            self.w32(a, status);
            self.w32(a + 4, info);
        }
    }
    /// Fin d'une entrée-sortie : bloc d'état, événement, APC, port.
    fn io_done(&mut self, obj: u32, event: u32, apc: u32, apc_ctx: u32, iosb: u32, status: u32, info: u32) -> u32 {
        self.iosb(iosb, status, info);
        if let Some(e) = self.by_handle(event) {
            self.set_event(e, 1);
        }
        if self.k.files.contains_key(&obj) {
            self.set_event(obj + 0x38, 1);
        }
        if apc != 0 && status < 0x8000_0000 {
            let cur = self.k.cur;
            self.k.threads[cur].apcs.push_back(Apc { kernel: 0, normal: apc, ctx: apc_ctx, arg1: iosb, arg2: 0 });
        }
        status
    }
    fn read_file(&mut self) -> Act {
        // (poignée, événement, apc, contexte, iosb, tampon, longueur, décalage)
        let (h, ev, apc, ctx, io, buf, len, off) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4), self.arg(5), self.arg(6), self.arg(7));
        let Some(o) = self.by_handle(h) else { return Act::Ret(STATUS_INVALID_HANDLE, 8) };
        let at = if off != 0 { Some(self.r64(off)) } else { None };
        let Some(f) = self.k.files.get_mut(&o) else { return Act::Ret(STATUS_INVALID_HANDLE, 8) };
        let pos = match at {
            Some(p) if p < 0xFFFF_FFFF_FFFF_FFFE => p,
            _ => f.pos,
        };
        let d = f.node.read(pos, len as usize);
        f.pos = pos + d.len() as u64;
        self.cpu.mem.put_bytes(buf, &d);
        let st = if d.is_empty() && len > 0 { STATUS_END_OF_FILE } else { STATUS_SUCCESS };
        let s = self.io_done(o, ev, apc, ctx, io, st, d.len() as u32);
        Act::Ret(s, 8)
    }
    fn write_file(&mut self) -> Act {
        let (h, ev, apc, ctx, io, buf, len, off) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4), self.arg(5), self.arg(6), self.arg(7));
        let Some(o) = self.by_handle(h) else { return Act::Ret(STATUS_INVALID_HANDLE, 8) };
        let at = if off != 0 { Some(self.r64(off)) } else { None };
        let d = self.cpu.mem.bytes(buf, len as usize);
        let Some(f) = self.k.files.get_mut(&o) else { return Act::Ret(STATUS_INVALID_HANDLE, 8) };
        let pos = match at {
            Some(u64::MAX) => f.node.size(),
            Some(p) if p < 0xFFFF_FFFF_FFFF_FFFE => p,
            _ => f.pos,
        };
        let ok = f.node.write(pos, &d);
        f.pos = pos + d.len() as u64;
        let s = self.io_done(o, ev, apc, ctx, io, if ok { STATUS_SUCCESS } else { STATUS_ACCESS_DENIED }, if ok { len } else { 0 });
        Act::Ret(s, 8)
    }
    fn query_file(&mut self, o: u32, buf: u32, len: u32, class: u32) -> (u32, u32) {
        let Some(f) = self.k.files.get(&o) else { return (STATUS_INVALID_HANDLE, 0) };
        let (size, dir, pos, del) = (f.node.size(), f.dir, f.pos, f.delete);
        let ro = f.volume.read_only();
        let attr = if dir { 0x10 } else { 0x80 } | if ro { 1 } else { 0 };
        let alloc = size.next_multiple_of(if ro { 2048 } else { 16384 });
        let out: Vec<u8> = match class {
            4 => {
                let mut v: Vec<u8> = (0..4).flat_map(|_| BOOT_TIME.to_le_bytes()).collect();
                v.extend((attr as u32).to_le_bytes());
                v.extend([0; 4]);
                v
            }
            5 => {
                let mut v: Vec<u8> = alloc.to_le_bytes().to_vec();
                v.extend(size.to_le_bytes());
                v.extend(1u32.to_le_bytes());
                v.extend([del as u8, dir as u8, 0, 0]);
                v
            }
            6 => (o as u64).to_le_bytes().to_vec(),
            14 => pos.to_le_bytes().to_vec(),
            16 => 0u32.to_le_bytes().to_vec(),
            34 => {
                let mut v: Vec<u8> = (0..4).flat_map(|_| BOOT_TIME.to_le_bytes()).collect();
                v.extend(alloc.to_le_bytes());
                v.extend(size.to_le_bytes());
                v.extend((attr as u32).to_le_bytes());
                v.extend([0; 4]);
                v
            }
            _ => return (STATUS_INVALID_PARAMETER, 0),
        };
        let n = out.len().min(len as usize);
        self.cpu.mem.put_bytes(buf, &out[..n]);
        (STATUS_SUCCESS, n as u32)
    }
    fn set_file(&mut self, o: u32, buf: u32, class: u32) -> u32 {
        let (v64, v8) = (self.r64(buf), self.r8(buf));
        let rename = if class == 10 {
            let s = buf + 8;
            let n = self.ansi(s);
            let root = self.r32(buf + 4);
            self.resolve(root, &n)
        } else {
            None
        };
        let Some(f) = self.k.files.get_mut(&o) else { return STATUS_INVALID_HANDLE };
        match class {
            10 => match rename {
                Some((_, to)) => {
                    let (vol, from) = (f.volume.clone(), f.path.clone());
                    f.node = fs::Node::Dir;
                    if vol.rename(&from, &to) {
                        f.path = to;
                        STATUS_SUCCESS
                    } else {
                        STATUS_ACCESS_DENIED
                    }
                }
                None => STATUS_OBJECT_PATH_NOT_FOUND,
            },
            13 => {
                if f.volume.read_only() {
                    return STATUS_ACCESS_DENIED;
                }
                f.delete = v8 != 0;
                STATUS_SUCCESS
            }
            14 => {
                f.pos = v64;
                STATUS_SUCCESS
            }
            20 => {
                if f.node.set_size(v64) {
                    STATUS_SUCCESS
                } else {
                    STATUS_ACCESS_DENIED
                }
            }
            4 | 19 | 30 => STATUS_SUCCESS,
            _ => STATUS_INVALID_PARAMETER,
        }
    }
    /// Entrées d'un dossier, une par appel (ou plusieurs selon la place).
    fn query_dir(&mut self) -> Act {
        // (poignée, événement, apc, contexte, iosb, tampon, longueur, classe, masque, recommencer)
        let (h, io, buf, len, mask, restart) = (self.arg(0), self.arg(4), self.arg(5), self.arg(6), self.arg(8), self.arg(9));
        let Some(o) = self.by_handle(h) else { return Act::Ret(STATUS_INVALID_HANDLE, 10) };
        let pattern = self.ansi(mask);
        let Some(f) = self.k.files.get_mut(&o) else { return Act::Ret(STATUS_INVALID_HANDLE, 10) };
        let first = f.list.is_none();
        if first || restart & 0xFF != 0 {
            f.list = Some(f.volume.list(&f.path).into_iter().filter(|e| fs::matches(&pattern, &e.name)).collect());
        }
        let Some(e) = f.list.as_mut().unwrap().pop_front() else {
            let s = if first { STATUS_NO_SUCH_FILE } else { STATUS_NO_MORE_FILES };
            self.iosb(io, s, 0);
            return Act::Ret(s, 10);
        };
        let mut v: Vec<u8> = vec![0; 8];
        v.extend((0..4).flat_map(|_| BOOT_TIME.to_le_bytes()));
        v.extend(e.size.to_le_bytes());
        v.extend(e.size.next_multiple_of(2048).to_le_bytes());
        v.extend(if e.dir { 0x10u32 } else { 0x80 }.to_le_bytes());
        v.extend((e.name.len() as u32).to_le_bytes());
        v.extend(e.name.bytes());
        v.truncate(len as usize);
        self.cpu.mem.put_bytes(buf, &v);
        self.iosb(io, STATUS_SUCCESS, v.len() as u32);
        Act::Ret(STATUS_SUCCESS, 10)
    }

    // --- Création d'objets nommés ---
    fn create_named(&mut self, out: u32, oa: u32, kind: Kind, size: u32, init: impl Fn(&mut Self, u32)) -> u32 {
        let (_, name) = self.oa_name(oa);
        if !name.is_empty() {
            if let Some(o) = self.named(&name, kind) {
                self.reference(o);
                let h = self.handle(o);
                self.w32(out, h);
                return 0x4000_0000; // existait déjà
            }
        }
        let o = self.object(kind, size, (!name.is_empty()).then_some(name));
        if o == 0 {
            return STATUS_NO_MEMORY;
        }
        init(self, o);
        let h = self.handle(o);
        self.w32(out, h);
        STATUS_SUCCESS
    }
    fn set_timer(&mut self, t: u32, due: u64, period: u32, dpc: u32, apc: Option<(usize, u32, u32)>) -> u32 {
        let was = self.k.timers.iter().position(|x| x.addr == t);
        if let Some(k) = was {
            self.k.timers.swap_remove(k);
        }
        self.w32(t + 4, 0);
        self.w8(t + 3, 1);
        self.w64(t + 0x10, due);
        self.w32(t + 0x20, dpc);
        self.w32(t + 0x24, period);
        self.k.timers.push(Timer { addr: t, due, period, dpc, apc });
        was.is_some() as u32
    }
    fn release_mutant(&mut self, m: u32) -> Result<u32, u32> {
        let kt = self.k.threads[self.k.cur].kt;
        if self.r32(m + 0x18) != kt {
            return Err(STATUS_MUTANT_NOT_OWNED);
        }
        let s = self.r32(m + 4);
        self.w32(m + 4, s.wrapping_add(1));
        if s as i32 + 1 == 1 {
            self.w32(m + 0x18, 0);
            self.wake();
        }
        Ok(s)
    }
    fn release_semaphore(&mut self, s: u32, n: u32) -> Result<u32, u32> {
        let old = self.r32(s + 4);
        let lim = self.r32(s + 0x10);
        if old as i64 + n as i64 > lim as i64 {
            return Err(STATUS_SEMAPHORE_LIMIT);
        }
        self.w32(s + 4, old + n);
        self.wake();
        Ok(old)
    }
    /// Insère un fil dans la file d'un objet de synchronisation, l'attend ; `h` : poignée.
    fn wait_handle(&mut self, h: u32, timeout: u32, alertable: bool, n: u32) -> Act {
        match self.by_handle(h) {
            Some(o) => {
                let o = self.header(o);
                self.wait(vec![o], false, timeout, alertable, n)
            }
            None => Act::Ret(STATUS_INVALID_HANDLE, n),
        }
    }
    fn suspend(&mut self, t: usize) -> u32 {
        let old = self.k.threads[t].suspend;
        self.k.threads[t].suspend += 1;
        let kt = self.k.threads[t].kt;
        self.w8(kt + 0x75, old as u32 + 1);
        if self.k.threads[t].state == State::Ready {
            self.k.threads[t].state = State::Suspended;
        }
        old as u32
    }
    fn resume_thread(&mut self, t: usize) -> u32 {
        let old = self.k.threads[t].suspend;
        if old > 0 {
            self.k.threads[t].suspend -= 1;
            let kt = self.k.threads[t].kt;
            self.w8(kt + 0x75, old as u32 - 1);
            if old == 1 && self.k.threads[t].state == State::Suspended {
                self.k.threads[t].state = State::Ready;
            }
        }
        old as u32
    }
    fn set_priority(&mut self, t: usize, p: i32) -> u32 {
        let old = self.k.threads[t].prio;
        self.k.threads[t].prio = p.clamp(1, 31);
        let kt = self.k.threads[t].kt;
        self.w8(kt + 0x32, p as u32);
        old as u32
    }
    fn ansi_string(&mut self, dst: u32, src: u32) {
        let n = if src == 0 { 0 } else { self.cstr(src).len() as u32 };
        self.w16(dst, n);
        self.w16(dst + 2, if src == 0 { 0 } else { n + 1 });
        self.w32(dst + 4, src);
    }
    fn protect_at(&mut self, a: u32) -> u32 {
        let e = self.cpu.mem.pt[(a >> 12) as usize];
        if e & crate::x86::mem::P_PRESENT == 0 {
            0
        } else if e & crate::x86::mem::P_WRITE != 0 {
            4
        } else {
            2
        }
    }
    fn enter_cs(&mut self, cs: u32, block: bool, n: u32) -> Act {
        // {événement 0x10 ; compteur ; récursion ; propriétaire}
        let kt = self.k.threads[self.k.cur].kt;
        let lock = self.r32(cs + 0x10).wrapping_add(1);
        if lock == 0 {
            self.w32(cs + 0x10, 0);
            self.w32(cs + 0x18, kt);
            self.w32(cs + 0x14, 1);
            return Act::Ret(1, n);
        }
        if self.r32(cs + 0x18) == kt {
            self.w32(cs + 0x10, lock);
            let r = self.r32(cs + 0x14);
            self.w32(cs + 0x14, r + 1);
            return Act::Ret(1, n);
        }
        if !block {
            return Act::Ret(0, n);
        }
        // Attente : le verrou est transmis par LeaveCriticalSection (événement), propriétaire écrit alors.
        self.w32(cs + 0x10, lock);
        self.w32(cs + 0x14, 1);
        let a = self.wait(vec![cs], false, 0, false, n);
        if matches!(a, Act::Ret(..)) {
            self.w32(cs + 0x18, kt);
            return Act::Ret(1, n);
        }
        a
    }
    fn leave_cs(&mut self, cs: u32) {
        let r = self.r32(cs + 0x14).wrapping_sub(1);
        self.w32(cs + 0x14, r);
        let lock = self.r32(cs + 0x10).wrapping_sub(1);
        self.w32(cs + 0x10, lock);
        if r == 0 {
            self.w32(cs + 0x18, 0);
            if lock as i32 >= 0 {
                // Un fil attend : il devient propriétaire.
                let next = self.k.threads.iter().position(|t| t.state == State::Waiting && t.wait.as_ref().is_some_and(|w| w.objs.len() == 1 && w.objs[0] == cs));
                if let Some(t) = next {
                    let kt = self.k.threads[t].kt;
                    self.w32(cs + 0x14, 1);
                    self.w32(cs + 0x18, kt);
                    self.ready(t, STATUS_SUCCESS);
                }
            }
        }
    }
    /// Pile des fils : table des correspondances.
    fn thread_handle(&mut self, h: u32) -> Option<usize> {
        let o = self.by_handle(h)?;
        self.thread_of(o)
    }

    pub fn export(&mut self, ord: u32) -> Act {
        use Act::*;
        let (ecx, edx) = (self.cpu.r[ECX], self.cpu.r[EDX]);
        match ord {
            // --- Av ---
            1 => Ret(self.k.saved_data, 0),
            2 => {
                // AvSendTVEncoderOption(registres, option, paramètre, résultat)
                let (opt, out) = (self.arg(1), self.arg(3));
                let v = match opt {
                    // Câble AV standard, NTSC, 60 Hz ; capacités.
                    6 => 0x0000_0101 | 0x0040_0000,
                    _ => 0,
                };
                if out != 0 {
                    self.w32(out, v);
                }
                Ret(0, 4)
            }
            3 => {
                // AvSetDisplayMode(registres, étape, mode, format, pas, image)
                let (regs, mode, format, pitch, fb) = (self.arg(0), self.arg(2), self.arg(3), self.arg(4), self.arg(5));
                let _ = regs;
                self.cpu.mem.dev.write(0xFD68_1000, 4, mode);
                self.cpu.mem.dev.write(0xFD68_1004, 4, format);
                self.cpu.mem.dev.write(0xFD68_1008, 4, pitch);
                self.cpu.mem.dev.write(0xFD60_0800, 4, fb);
                Ret(0, 6)
            }
            4 => {
                self.k.saved_data = self.arg(0);
                Ret(0, 1)
            }
            // --- Dbg ---
            5 => Ret(0, 0),
            6 | 9 => Ret(0, if ord == 6 { 1 } else { 2 }),
            7 | 11 => Ret(0, 3),
            8 => {
                let f = self.arg(0);
                let fmt = self.cstr(f);
                let args = self.cpu.r[ESP] + 8;
                let s = self.format(&fmt, args);
                self.k.debug.push_str(&s);
                if self.k.trace {
                    eprint!("{s}");
                }
                Ret(0, 0)
            }
            10 => Ret(0, 3),
            // --- Ex ---
            12 | 13 | 28 => Ret(0, 1), // verrous lecteurs/rédacteurs : un seul processeur
            14 => {
                let n = self.arg(0);
                Ret(self.pool_alloc(n), 1)
            }
            15 => {
                let n = self.arg(0);
                Ret(self.pool_alloc(n), 2)
            }
            17 => {
                let a = self.arg(0);
                self.pool_release(a);
                Ret(0, 1)
            }
            18 => {
                let a = self.arg(0);
                self.w32(a, !0);
                Ret(0, 1)
            }
            19 => {
                let (a, lo, hi) = (self.arg(0), self.arg(1), self.arg(2));
                let v = self.r64(a);
                self.w64(a, v.wrapping_add(lo as u64 | (hi as u64) << 32));
                Ret64(v, 4)
            }
            20 => {
                let v = self.r64(ecx);
                self.w64(ecx, v.wrapping_add(edx as u64));
                Ret(0, 0)
            }
            21 => {
                let cmp = self.arg(0);
                let (v, new, c) = (self.r64(ecx), self.r64(edx), self.r64(cmp));
                if v == c {
                    self.w64(ecx, new);
                }
                Ret64(v, 1)
            }
            23 => {
                let a = self.arg(0);
                Ret(self.k.pool.get(&a).copied().unwrap_or(0), 1)
            }
            24 => {
                // ExQueryNonVolatileSetting(valeur, type, tampon, taille, taille rendue)
                let (idx, ty, buf, len, out) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4));
                let v: u32 = match idx {
                    7 => 1,             // langue : anglais
                    8 => 0,             // vidéo
                    9 => 0,             // son : stéréo
                    0xB => 0,           // contrôle parental
                    0x100 => 0x0040_0100, // norme vidéo du constructeur : NTSC-M
                    0x104 => 1,         // région
                    0x103 => 0x0040_0100,
                    _ => 0,
                };
                if ty != 0 {
                    self.w32(ty, 4);
                }
                for k in 0..len {
                    self.w8(buf + k, 0);
                }
                if len >= 4 {
                    self.w32(buf, v);
                }
                if out != 0 {
                    self.w32(out, if idx == 0xFFFF { 256 } else { 4 });
                }
                Ret(STATUS_SUCCESS, 5)
            }
            25 => Ret(STATUS_SUCCESS, 3),
            26 => {
                let r = self.arg(0);
                self.raise_record(r);
                Switched
            }
            27 | 303 => {
                let s = self.arg(0);
                let eip = self.r32(self.cpu.r[ESP]);
                self.ret(0, 1);
                self.raise(s, 0, eip, &[]);
                Switched
            }
            29 => Ret(STATUS_SUCCESS, 4),
            32 | 33 => {
                // ExfInterlockedInsert{Head,Tail}List(ECX tête, EDX entrée)
                let r = if ord == 32 {
                    let n = self.r32(ecx);
                    self.w32(edx, n);
                    self.w32(edx + 4, ecx);
                    self.w32(n + 4, edx);
                    self.w32(ecx, edx);
                    if n == ecx { 0 } else { n }
                } else {
                    let p = self.r32(ecx + 4);
                    self.w32(edx, ecx);
                    self.w32(edx + 4, p);
                    self.w32(p, edx);
                    self.w32(ecx + 4, edx);
                    if p == ecx { 0 } else { p }
                };
                Ret(r, 0)
            }
            34 => {
                let n = self.r32(ecx);
                if n == ecx {
                    return Ret(0, 0);
                }
                let nn = self.r32(n);
                self.w32(ecx, nn);
                self.w32(nn + 4, ecx);
                Ret(n, 0)
            }
            35 => Ret(16, 0),
            36 => Ret(0, 0),
            37 => Ret(STATUS_SUCCESS, 1),
            // --- Hal ---
            38 | 48 => Ret(0, 0),
            39 => Ret(0, 1),
            43 => Ret(0, 2),
            44 => {
                let (line, out) = (self.arg(0), self.arg(1));
                if out != 0 {
                    self.w8(out, 26u32.wrapping_sub(line));
                }
                Ret(line + 0x30, 2)
            }
            45 => {
                // HalReadSMBusValue(adresse, commande, mot, résultat)
                let (addr, cmd, out) = (self.arg(0), self.arg(1), self.arg(3));
                let v = match (addr & 0xFE, cmd) {
                    (0x20, 1) => 0x50,   // version du contrôleur
                    (0x20, 3) => 0x60,   // plateau : disque présent
                    (0x20, 4) => 0x01,   // câble AV standard
                    (0x20, 9 | 10) => 0x28, // températures
                    (0x20, 0x0F) => 0,
                    _ => 0,
                };
                self.w32(out, v);
                Ret(STATUS_SUCCESS, 4)
            }
            46 => {
                // HalReadWritePCISpace(bus, emplacement, registre, tampon, longueur, écriture)
                let (bus, slot, reg, buf, len, write) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4), self.arg(5));
                if write & 0xFF == 0 {
                    for k in 0..len {
                        self.w8(buf + k, 0);
                    }
                    let v = match (bus, slot, reg) {
                        (0, 0, 0) => 0x02A5_10DE,
                        (0, 0x60, 0x6C) => 0x0000_1608, // diviseurs : 733 MHz
                        (1, 0, 0) => 0x02A0_10DE,
                        _ => 0,
                    };
                    if len >= 4 {
                        self.w32(buf, v);
                    }
                }
                Ret(0, 6)
            }
            47 => {
                let (r, on) = (self.arg(0), self.arg(1));
                if on & 0xFF != 0 {
                    self.k.shutdown.push(r);
                } else {
                    self.k.shutdown.retain(|&x| x != r);
                }
                Ret(0, 2)
            }
            49 | 360 => {
                self.k.reboot = true;
                self.halt("retour au tableau de bord (HalReturnToFirmware)".into());
                Switched
            }
            50 => Ret(STATUS_SUCCESS, 4),
            // --- Interlocked (fastcall) ---
            51 => {
                let cmp = self.arg(0);
                let v = self.r32(ecx);
                if v == cmp {
                    self.w32(ecx, edx);
                }
                Ret(v, 1)
            }
            52 | 53 => {
                let v = self.r32(ecx).wrapping_add(if ord == 53 { 1 } else { !0 });
                self.w32(ecx, v);
                Ret(v, 0)
            }
            54 => {
                let v = self.r32(ecx);
                self.w32(ecx, edx);
                Ret(v, 0)
            }
            55 => {
                let v = self.r32(ecx);
                self.w32(ecx, v.wrapping_add(edx));
                Ret(v, 0)
            }
            56 => {
                let v = self.r32(ecx);
                self.w32(ecx, 0);
                self.w16(ecx + 4, 0);
                Ret(v, 0)
            }
            57 => {
                let v = self.r32(ecx);
                if v != 0 {
                    let n = self.r32(v);
                    self.w32(ecx, n);
                    let d = self.r16(ecx + 4);
                    self.w16(ecx + 4, d.wrapping_sub(1));
                }
                Ret(v, 0)
            }
            58 => {
                let v = self.r32(ecx);
                self.w32(edx, v);
                self.w32(ecx, edx);
                let d = self.r16(ecx + 4);
                self.w16(ecx + 4, d + 1);
                let s = self.r16(ecx + 6);
                self.w16(ecx + 6, s + 1);
                Ret(v, 0)
            }
            // --- Io ---
            66 => {
                // IoCreateFile : comme NtCreateFile, un argument de plus (options).
                let (out, oa, io, disp, opt) = (self.arg(0), self.arg(2), self.arg(3), self.arg(7), self.arg(8));
                let (s, h, info) = self.open_file(oa, disp, opt);
                self.w32(out, h);
                self.iosb(io, s, info);
                Ret(s, 10)
            }
            67 => {
                let (a, b) = (self.arg(0), self.arg(1));
                let (l, t) = (self.ansi(a), self.ansi(b));
                let key = l.to_ascii_lowercase();
                if self.k.links.contains_key(&key) {
                    return Ret(STATUS_OBJECT_NAME_COLLISION, 2);
                }
                self.k.links.insert(key, t);
                Ret(STATUS_SUCCESS, 2)
            }
            69 => {
                let a = self.arg(0);
                let l = self.ansi(a).to_ascii_lowercase();
                Ret(if self.k.links.remove(&l).is_some() { STATUS_SUCCESS } else { STATUS_OBJECT_NAME_NOT_FOUND }, 1)
            }
            59 | 72 | 73 | 77 | 78 | 81 | 359 => Ret(0, [(59, 1), (72, 1), (73, 3), (77, 1), (78, 2), (81, 1), (359, 1)].iter().find(|x| x.0 == ord).unwrap().1),
            60 => Ret(0, 6),
            61 => Ret(0, 9),
            62 => Ret(0, 7),
            63 => Ret(STATUS_SUCCESS, 5),
            65 => Ret(STATUS_NOT_IMPLEMENTED, 6),
            68 => Ret(0, 1),
            74 => Ret(0xC000_0010, 2),
            75 => {
                let (o, class, len, buf, out) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4));
                let (s, n) = self.query_file(o, buf, len, class);
                if out != 0 {
                    self.w32(out, n);
                }
                Ret(s, 5)
            }
            79 => Ret(STATUS_SUCCESS, 5),
            80 => Ret(0, 4),
            82 => Ret(0, 2),
            83 => Ret(0, 3),
            84 => Ret(STATUS_SUCCESS, 8),
            85 => Ret(STATUS_SUCCESS, 5),
            86 | 87 => Ret(STATUS_SUCCESS, 0),
            90 | 91 => Ret(STATUS_SUCCESS, 1),
            // --- Ke ---
            92 => {
                let t = self.arg(0);
                match self.thread_of(t) {
                    Some(t) => Ret(self.resume_thread(t), 1),
                    None => Ret(0, 1),
                }
            }
            93 => {
                let t = self.arg(0);
                if let Some(t) = self.thread_of(t) {
                    if self.k.threads[t].state == State::Waiting && self.k.threads[t].wait.as_ref().is_some_and(|w| w.alertable) {
                        self.ready(t, STATUS_ALERTED);
                    }
                }
                Ret(0, 2)
            }
            94 => Ret(0, 2),
            95 | 96 => {
                let (c, a, b, d, e) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4));
                self.halt(format!("KeBugCheck {c:x} ({a:x} {b:x} {d:x} {e:x})"));
                Switched
            }
            97 => {
                let t = self.arg(0);
                let n = self.k.timers.len();
                self.k.timers.retain(|x| x.addr != t);
                self.w8(t + 3, 0);
                Ret((n != self.k.timers.len()) as u32, 1)
            }
            98 => {
                let i = self.arg(0);
                let line = self.r32(i + 8).wrapping_sub(0x30);
                if self.r8(i + 0x10) != 0 {
                    return Ret(0, 1);
                }
                self.w8(i + 0x10, 1);
                self.k.irqs.insert(line, i);
                Ret(1, 1)
            }
            99 => {
                let (al, p) = (self.arg(1), self.arg(2));
                self.wait(Vec::new(), false, p, al & 0xFF != 0, 3)
            }
            100 => {
                let i = self.arg(0);
                let was = self.r8(i + 0x10);
                self.w8(i + 0x10, 0);
                self.k.irqs.retain(|_, v| *v != i);
                Ret(was, 1)
            }
            101 => {
                let kt = self.k.threads[self.k.cur].kt;
                let v = self.r32(kt + 0x68);
                self.w32(kt + 0x68, v.wrapping_sub(1));
                Ret(0, 0)
            }
            121 => Ret(self.k.in_dpc as u32, 0),
            122 => {
                let kt = self.k.threads[self.k.cur].kt;
                let v = self.r32(kt + 0x68);
                self.w32(kt + 0x68, v.wrapping_add(1));
                Ret(0, 0)
            }
            103 => Ret(self.irql(), 0),
            104 => Ret(self.k.threads[self.k.cur].kt, 0),
            105 => {
                // KeInitializeApc(apc, fil, routine noyau, abandon, routine, mode, contexte)
                let a: Vec<u32> = (0..7).map(|k| self.arg(k)).collect();
                self.w32(a[0], 0x12 | 0x28 << 16);
                self.w32(a[0] + 4, a[1]);
                self.w32(a[0] + 16, a[2]);
                self.w32(a[0] + 20, a[3]);
                self.w32(a[0] + 24, a[4]);
                self.w32(a[0] + 28, a[6]);
                Ret(0, 7)
            }
            118 => {
                // KeInsertQueueApc(apc, arg1, arg2, priorité)
                let (a, x, y) = (self.arg(0), self.arg(1), self.arg(2));
                let (t, n, c) = (self.r32(a + 4), self.r32(a + 24), self.r32(a + 28));
                if let Some(t) = self.thread_of(t) {
                    if n != 0 {
                        self.k.threads[t].apcs.push_back(Apc { kernel: 0, normal: n, ctx: c, arg1: x, arg2: y });
                        self.kick_apc(t);
                    }
                    return Ret(1, 4);
                }
                Ret(0, 4)
            }
            106 => {
                let q = self.arg(0);
                self.w32(q, 0x14 | 0x10 << 16);
                self.w32(q + 4, q + 4);
                self.w32(q + 8, q + 4);
                self.w32(q + 12, 0);
                Ret(0, 1)
            }
            114 | 115 => {
                let (q, e) = (self.arg(0), self.arg(1));
                let n = if ord == 114 { 3 } else { 2 };
                if self.r8(q + 12) == 0 {
                    self.w8(q + 12, 1);
                    return Ret(0, n);
                }
                let p = self.r32(q + 8);
                self.w32(e, q + 4);
                self.w32(e + 4, p);
                self.w32(p, e);
                self.w32(q + 8, e);
                Ret(1, n)
            }
            133 | 134 => {
                let q = self.arg(0);
                let n = if ord == 133 { 2 } else { 1 };
                let e = self.r32(q + 4);
                if e == q + 4 {
                    self.w8(q + 12, 0);
                    return Ret(0, n);
                }
                let nx = self.r32(e);
                self.w32(q + 4, nx);
                self.w32(nx + 4, q + 4);
                Ret(e, n)
            }
            135 => Ret(0, 2),
            107 => {
                let (d, f, c) = (self.arg(0), self.arg(1), self.arg(2));
                self.w32(d, 0x13);
                self.w32(d + 0xC, f);
                self.w32(d + 0x10, c);
                Ret(0, 3)
            }
            108 => {
                let (e, ty, s) = (self.arg(0), self.arg(1), self.arg(2));
                self.init_header(e, ty & 1, 4, (s & 0xFF != 0) as u32);
                Ret(0, 3)
            }
            109 => {
                // KeInitializeInterrupt(objet, routine, contexte, vecteur, irql, mode, partagé)
                let a: Vec<u32> = (0..7).map(|k| self.arg(k)).collect();
                for k in 0..28 {
                    self.w32(a[0] + 4 * k, 0);
                }
                self.w32(a[0], a[1]);
                self.w32(a[0] + 4, a[2]);
                self.w32(a[0] + 8, a[3]);
                self.w32(a[0] + 12, a[4] & 0xFF);
                self.w8(a[0] + 0x11, a[6]);
                self.w8(a[0] + 0x12, a[5]);
                Ret(0, 7)
            }
            110 => {
                let (m, own) = (self.arg(0), self.arg(1));
                let kt = self.k.threads[self.k.cur].kt;
                let o = own & 0xFF != 0;
                self.init_header(m, T_MUTANT, 8, !o as u32);
                self.w32(m + 0x18, if o { kt } else { 0 });
                self.w32(m + 0x1C, 0);
                Ret(0, 2)
            }
            111 => {
                let q = self.arg(0);
                self.init_header(q, T_QUEUE, 10, 0);
                for o in [0x10, 0x20] {
                    self.w32(q + o, q + o);
                    self.w32(q + o + 4, q + o);
                }
                Ret(0, 2)
            }
            116 | 117 => {
                let (q, e) = (self.arg(0), self.arg(1));
                let old = self.r32(q + 4);
                if ord == 117 {
                    let p = self.r32(q + 0x14);
                    self.w32(e, q + 0x10);
                    self.w32(e + 4, p);
                    self.w32(p, e);
                    self.w32(q + 0x14, e);
                } else {
                    let n = self.r32(q + 0x10);
                    self.w32(e, n);
                    self.w32(e + 4, q + 0x10);
                    self.w32(n + 4, e);
                    self.w32(q + 0x10, e);
                }
                self.w32(q + 4, old + 1);
                // Un fil en attente sur la file reçoit l'entrée.
                let w = self.k.threads.iter().position(|t| t.state == State::Waiting && t.wait.as_ref().is_some_and(|w| w.objs == [q]));
                if let Some(t) = w {
                    let e = self.unqueue(q);
                    self.ready(t, e);
                }
                Ret(old, 2)
            }
            136 => {
                let (q, to) = (self.arg(0), self.arg(2));
                if self.r32(q + 4) as i32 > 0 {
                    return Ret(self.unqueue(q), 3);
                }
                // L'attente rend l'entrée par `ready`.
                self.wait(vec![q], false, to, false, 3)
            }
            141 => Ret(0, 1),
            112 => {
                let (s, n, lim) = (self.arg(0), self.arg(1), self.arg(2));
                self.init_header(s, T_SEMAPHORE, 5, n);
                self.w32(s + 0x10, lim);
                Ret(0, 3)
            }
            113 => {
                let (t, ty) = (self.arg(0), self.arg(1));
                self.init_header(t, T_NOTIF_TIMER + (ty & 1), 10, 0);
                self.w32(t + 0x20, 0);
                self.w32(t + 0x24, 0);
                Ret(0, 2)
            }
            119 => {
                let (d, a, b) = (self.arg(0), self.arg(1), self.arg(2));
                Ret(self.queue_dpc(d, a, b) as u32, 3)
            }
            137 => {
                let d = self.arg(0);
                let n = self.k.dpcs.len();
                self.k.dpcs.retain(|&x| x != d);
                self.w8(d + 2, 0);
                Ret((n != self.k.dpcs.len()) as u32, 1)
            }
            123 => {
                let e = self.arg(0);
                let old = self.set_event(e, 1);
                self.w32(e + 4, 0);
                Ret(old, 3)
            }
            124 => {
                let t = self.arg(0);
                Ret(self.thread_of(t).map_or(0, |t| (self.k.threads[t].base_prio - 8) as u32), 1)
            }
            125 => Ret64(now100(self.cpu), 0),
            126 => Ret64(self.cpu.cycles(), 0),
            127 => Ret64(CPU_HZ, 0),
            128 => {
                let p = self.arg(0);
                let t = BOOT_TIME + now100(self.cpu);
                self.w64(p, t);
                Ret(0, 1)
            }
            129 | 130 => {
                let o = self.irql();
                self.set_irql(if ord == 129 { 2 } else { 28 });
                Ret(o, 0)
            }
            131 => {
                let m = self.arg(0);
                match self.release_mutant(m) {
                    Ok(v) => Ret(v, 4),
                    Err(_) => Ret(0, 4),
                }
            }
            132 => {
                let (s, n) = (self.arg(0), self.arg(2));
                match self.release_semaphore(s, n) {
                    Ok(v) => Ret(v, 4),
                    Err(_) => Ret(0, 4),
                }
            }
            138 => {
                let e = self.arg(0);
                let old = self.r32(e + 4);
                self.w32(e + 4, 0);
                Ret(old, 1)
            }
            139 | 142 => Ret(STATUS_SUCCESS, 1), // état FPU gardé par fil
            140 => {
                let t = self.arg(0);
                Ret(self.thread_of(t).map_or(0, |t| self.resume_thread(t)), 1)
            }
            143 => {
                let (t, inc) = (self.arg(0), self.arg(1) as i32);
                match self.thread_of(t) {
                    Some(t) => {
                        let old = self.k.threads[t].base_prio - 8;
                        let p = if inc >= 16 { 15 } else if inc <= -16 { 1 } else { (8 + inc).clamp(1, 15) };
                        self.k.threads[t].base_prio = p;
                        let kt = self.k.threads[t].kt;
                        self.w8(kt + 0x70, p as u32);
                        self.set_priority(t, p);
                        Ret(old as u32, 2)
                    }
                    None => Ret(0, 2),
                }
            }
            144 => Ret(0, 2),
            145 => {
                let e = self.arg(0);
                Ret(self.set_event(e, 1), 3)
            }
            146 => {
                let (e, t) = (self.arg(0), self.arg(1));
                if t != 0 {
                    self.w32(t, 0);
                }
                self.set_event(e, 1);
                Ret(0, 2)
            }
            147 => Ret(0, 2),
            148 => {
                let (t, p) = (self.arg(0), self.arg(1) as i32);
                Ret(self.thread_of(t).map_or(0, |t| self.set_priority(t, p)), 2)
            }
            149 | 150 => {
                // KeSetTimer(t, échéance 64 bits, dpc) ; Ex : (t, échéance, période, dpc)
                let t = self.arg(0);
                let due = self.due_arg(1);
                let (period, dpc, n) = if ord == 149 { (0, self.arg(3), 4) } else { (self.arg(3), self.arg(4), 5) };
                Ret(self.set_timer(t, due, period, dpc, None), n)
            }
            151 => {
                // KeStallExecutionProcessor(µs)
                let us = self.arg(0).min(100_000);
                let c = (us as u64 * CPU_HZ / 1_000_000) as i32;
                self.cpu.budget -= c;
                Ret(0, 1)
            }
            152 => {
                let t = self.arg(0);
                match self.thread_of(t) {
                    Some(t) => {
                        let o = self.suspend(t);
                        self.ret(o, 1);
                        if t == self.k.cur {
                            self.switch();
                        }
                        Switched
                    }
                    None => Ret(0, 1),
                }
            }
            153 => {
                let (i, f, c) = (self.arg(0), self.arg(1), self.arg(2));
                let irql = self.irql();
                let up = self.r32(i + 12);
                self.set_irql(up);
                let r = self.call_guest(f, &[c]);
                self.set_irql(irql);
                Ret(r, 3)
            }
            155 => Ret(0, 1),
            158 => {
                // KeWaitForMultipleObjects(n, objets, type, raison, mode, alertable, délai, blocs)
                let (n, p, ty, al, to) = (self.arg(0), self.arg(1), self.arg(2), self.arg(5), self.arg(6));
                let objs = (0..n.min(64)).map(|k| self.r32(p + 4 * k)).collect::<Vec<_>>();
                let objs = objs.into_iter().map(|o| self.header(o)).collect();
                self.wait(objs, ty == 0, to, al & 0xFF != 0, 8)
            }
            159 => {
                let (o, al, to) = (self.arg(0), self.arg(3), self.arg(4));
                let o = self.header(o);
                self.wait(vec![o], false, to, al & 0xFF != 0, 5)
            }
            160 => {
                let o = self.irql();
                self.set_irql(ecx & 0xFF);
                Ret(o, 0)
            }
            161 => {
                self.set_irql(ecx & 0xFF);
                Ret(0, 0)
            }
            163 => {
                self.set_irql(ecx & 0xFF);
                Ret(0, 0)
            }
            // --- Mm ---
            165 | 166 => {
                let (size, lo, hi, align) = if ord == 165 { (self.arg(0), 0, 0x7FFF_FFFF, 0) } else { (self.arg(0), self.arg(1), self.arg(2), self.arg(3)) };
                let n = size.div_ceil(4096).max(1);
                let top = (hi >> 12).saturating_add(1).min((RAM >> 12) as u32);
                let p = self.k.take_contiguous(n as usize, (lo >> 12) as usize, top as usize, (align >> 12) as usize);
                match p {
                    Some(p) => {
                        self.k.contiguous.insert(p, n);
                        self.cpu.mem.touch_range(p, n * 4096);
                        self.cpu.mem.ram[p as usize..(p + n * 4096) as usize].fill(0);
                        Ret(0x8000_0000 | p, if ord == 165 { 1 } else { 5 })
                    }
                    None => Ret(0, if ord == 165 { 1 } else { 5 }),
                }
            }
            167 | 374 => {
                let n = self.arg(0);
                Ret(self.system_alloc(n), 2)
            }
            168 => {
                // MmClaimGpuInstanceMemory(taille, décalage) : fin de la mémoire, instance graphique en haut.
                let (size, pad) = (self.arg(0), self.arg(1));
                self.w32(pad, 0x10000);
                let _ = size;
                Ret(0x8000_0000 + RAM as u32 - 0x10000, 2)
            }
            169 => {
                let n = self.arg(0);
                let a = self.system_alloc(n);
                Ret(if a == 0 { 0 } else { a + n.next_multiple_of(4096) }, 2)
            }
            170 => {
                let lim = self.arg(1);
                self.system_free(lim);
                Ret(0, 2)
            }
            171 => {
                let p = self.arg(0) & 0x0FFF_FFFF;
                if let Some(n) = self.k.contiguous.remove(&p) {
                    for k in 0..n {
                        self.forget_code(p + k * 4096);
                        self.k.free_page(p + k * 4096);
                    }
                }
                Ret(0, 1)
            }
            172 | 375 => {
                let a = self.arg(0);
                Ret(self.system_free(a), 2)
            }
            173 => {
                let a = self.arg(0);
                Ret(self.cpu.mem.phys(a).unwrap_or(0), 1)
            }
            174 => {
                let a = self.arg(0);
                Ret(self.cpu.mem.phys(a).is_some() as u32, 1)
            }
            175 => Ret(0, 3),
            176 => Ret(0, 2),
            177 => Ret(self.arg(0), 3),
            178 => Ret(0, 3),
            179 => {
                let a = self.arg(0);
                Ret(self.protect_at(a), 1)
            }
            180 => {
                let a = self.arg(0);
                let p = a & 0x0FFF_FFFF;
                let n = self.k.contiguous.get(&p).or(self.k.system.get(&a)).copied().unwrap_or(0);
                Ret(n * 4096, 1)
            }
            181 => {
                let s = self.arg(0);
                let free = self.k.free_pages();
                for (k, v) in [0x24, (RAM >> 12) as u32, free, 0, 0, 0, 0, 0, 0].into_iter().enumerate() {
                    if k > 0 {
                        self.w32(s + 4 * k as u32, v);
                    }
                }
                Ret(STATUS_SUCCESS, 1)
            }
            182 => {
                let (a, n, p) = (self.arg(0), self.arg(1), self.arg(2));
                let pages = ((a & 0xFFF) + n).div_ceil(4096);
                if a < 0x8000_0000 || a >= 0xD000_0000 {
                    self.cpu.mem.protect(a & !0xFFF, pages as usize, p & 0x44 != 0);
                }
                Ret(0, 3)
            }
            183 => Ret(0, 2),
            376 => Ret(self.k.free_pages(), 0),
            377 | 378 => Ret(0, 2),
            184 => self.alloc_virtual(),
            199 => self.free_virtual(),
            204 => {
                // NtProtectVirtualMemory(base*, taille*, protection, ancienne*)
                let (pb, ps, prot, old) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3));
                let (b, s) = (self.r32(pb), self.r32(ps));
                let a = b & !0xFFF;
                let n = (b - a + s).div_ceil(4096);
                let was = self.protect_at(a);
                self.cpu.mem.protect(a, n as usize, prot & 0x44 != 0);
                self.w32(pb, a);
                self.w32(ps, n * 4096);
                if old != 0 {
                    self.w32(old, was);
                }
                Ret(STATUS_SUCCESS, 4)
            }
            217 => {
                let (a, out) = (self.arg(0), self.arg(1));
                let a = a & !0xFFF;
                let (base, size) = self.k.regions.range(..=a).next_back().filter(|(b, s)| a < **b + **s).map_or((0, 0), |(b, s)| (*b, *s));
                let prot = self.protect_at(a);
                let state = if prot != 0 { 0x1000 } else if size != 0 { 0x2000 } else { 0x10000 };
                let mut len = 0x1000;
                let end = if size != 0 { base + size } else { a.saturating_add(0x10_0000) };
                while a.wrapping_add(len) < end && self.protect_at(a + len) == prot && len < 0x400_0000 {
                    len += 0x1000;
                }
                for (k, v) in [a, base, if size != 0 { 4 } else { 0 }, len, state, prot, if size != 0 { 0x20000 } else { 0 }].into_iter().enumerate() {
                    self.w32(out + 4 * k as u32, v);
                }
                Ret(STATUS_SUCCESS, 2)
            }
            // --- Nt ---
            185 => {
                let (h, p) = (self.arg(0), self.arg(1));
                let Some(t) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 2) };
                let n = self.k.timers.len();
                self.k.timers.retain(|x| x.addr != t);
                if p != 0 {
                    self.w8(p, (n != self.k.timers.len()) as u32);
                }
                Ret(STATUS_SUCCESS, 2)
            }
            186 => {
                let h = self.arg(0);
                match self.by_handle(h) {
                    Some(e) => {
                        self.w32(e + 4, 0);
                        Ret(STATUS_SUCCESS, 1)
                    }
                    None => Ret(STATUS_INVALID_HANDLE, 1),
                }
            }
            187 => {
                let h = self.arg(0);
                Ret(self.close(h), 1)
            }
            188 => {
                let (out, oa) = (self.arg(0), self.arg(1));
                Ret(self.create_named(out, oa, Kind::Directory, 0x10, |_, _| {}), 2)
            }
            189 => {
                let (out, oa, ty, st) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3));
                Ret(self.create_named(out, oa, Kind::Event, 0x10, |s, o| s.init_header(o, ty & 1, 4, (st & 0xFF != 0) as u32)), 4)
            }
            190 => {
                let (out, oa, io, disp, opt) = (self.arg(0), self.arg(2), self.arg(3), self.arg(7), self.arg(8));
                let (s, h, info) = self.open_file(oa, disp, opt);
                self.w32(out, h);
                self.iosb(io, s, info);
                Ret(s, 9)
            }
            191 => {
                let (out, oa) = (self.arg(0), self.arg(2));
                let r = self.create_named(out, oa, Kind::IoCompletion, 0x28, |s, o| s.init_header(o, T_SEMAPHORE, 5, 0));
                let h = self.r32(out);
                if let Some(o) = self.by_handle(h) {
                    self.w32(o + 0x10, 0x7FFF_FFFF);
                }
                Ret(r, 4)
            }
            212 => Ret(STATUS_SUCCESS, 2),
            223 => {
                // NtRemoveIoCompletion(poignée, clé*, apc*, iosb*, délai*)
                let (h, pk, pa, io, to) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4));
                let Some(o) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 5) };
                if let Some(e) = self.k.completions.get_mut(&o).and_then(|q| q.pop_front()) {
                    let n = self.r32(o + 4);
                    self.w32(o + 4, n.saturating_sub(1));
                    self.w32(pk, e[0]);
                    self.w32(pa, e[1]);
                    self.iosb(io, e[2], e[3]);
                    return Ret(STATUS_SUCCESS, 5);
                }
                // Réessaie après un délai court, jusqu'à l'échéance.
                if to != 0 && self.r64(to) == 0 {
                    return Ret(STATUS_TIMEOUT, 5);
                }
                self.yield_now();
                Ret(STATUS_TIMEOUT, 5)
            }
            227 => {
                let (h, key, apc, st, info) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4));
                let Some(o) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 5) };
                self.k.completions.entry(o).or_default().push_back([key, apc, st, info]);
                let n = self.r32(o + 4);
                self.w32(o + 4, n + 1);
                self.wake();
                Ret(STATUS_SUCCESS, 5)
            }
            192 => {
                let (out, oa, own) = (self.arg(0), self.arg(1), self.arg(2));
                let kt = self.k.threads[self.k.cur].kt;
                Ret(
                    self.create_named(out, oa, Kind::Mutant, 0x20, |s, o| {
                        let on = own & 0xFF != 0;
                        s.init_header(o, T_MUTANT, 8, !on as u32);
                        s.w32(o + 0x18, if on { kt } else { 0 });
                    }),
                    3,
                )
            }
            193 => {
                let (out, oa, n, lim) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3));
                Ret(
                    self.create_named(out, oa, Kind::Semaphore, 0x14, |s, o| {
                        s.init_header(o, T_SEMAPHORE, 5, n);
                        s.w32(o + 0x10, lim);
                    }),
                    4,
                )
            }
            194 => {
                let (out, oa, ty) = (self.arg(0), self.arg(1), self.arg(2));
                Ret(self.create_named(out, oa, Kind::Timer, 0x28, |s, o| s.init_header(o, T_NOTIF_TIMER + (ty & 1), 10, 0)), 3)
            }
            195 => {
                let oa = self.arg(0);
                let (root, n) = self.oa_name(oa);
                match self.resolve(root, &n) {
                    Some((v, p)) if v.delete(&p) => Ret(STATUS_SUCCESS, 1),
                    _ => Ret(STATUS_OBJECT_NAME_NOT_FOUND, 1),
                }
            }
            196 | 200 => {
                // NtDeviceIoControlFile / NtFsControlFile(h, événement, apc, ctx, iosb, code, entrée…, sortie, taille)
                let (io, code, out, n) = (self.arg(4), self.arg(5), self.arg(8), self.arg(9));
                if out != 0 && n > 0 && n < 0x10000 {
                    for k in 0..n {
                        self.w8(out + k, 0);
                    }
                    // Géométrie du disque.
                    if code == 0x70000 && n >= 24 {
                        for (k, v) in [0x2000u32, 0, 12, 1, 63, 512].into_iter().enumerate() {
                            self.w32(out + 4 * k as u32, v);
                        }
                    }
                }
                self.iosb(io, STATUS_SUCCESS, n);
                Ret(STATUS_SUCCESS, 10)
            }
            197 => {
                let (h, out, opt) = (self.arg(0), self.arg(1), self.arg(2));
                let Some(o) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 3) };
                self.reference(o);
                let n = self.handle(o);
                self.w32(out, n);
                if opt & 1 != 0 {
                    self.close(h);
                }
                Ret(STATUS_SUCCESS, 3)
            }
            198 => {
                let io = self.arg(1);
                self.iosb(io, STATUS_SUCCESS, 0);
                Ret(STATUS_SUCCESS, 2)
            }
            201 => {
                let (out, oa) = (self.arg(0), self.arg(1));
                let (root, n) = self.oa_name(oa);
                let n = if n.is_empty() && root == 0xFFFF_FFFD { "\\??".to_string() } else { n };
                if n.eq_ignore_ascii_case("\\??") || n.eq_ignore_ascii_case("\\Device") || n == "\\" {
                    let o = match self.named(&n, Kind::Directory) {
                        Some(o) => {
                            self.reference(o);
                            o
                        }
                        None => self.object(Kind::Directory, 0x10, Some(n)),
                    };
                    let h = self.handle(o);
                    self.w32(out, h);
                    return Ret(STATUS_SUCCESS, 2);
                }
                match self.named(&n, Kind::Directory) {
                    Some(o) => {
                        self.reference(o);
                        let h = self.handle(o);
                        self.w32(out, h);
                        Ret(STATUS_SUCCESS, 2)
                    }
                    None => Ret(STATUS_OBJECT_NAME_NOT_FOUND, 2),
                }
            }
            202 => {
                let (out, oa, io, opt) = (self.arg(0), self.arg(2), self.arg(3), self.arg(5));
                let (s, h, info) = self.open_file(oa, 1, opt);
                self.w32(out, h);
                self.iosb(io, s, info);
                Ret(s, 6)
            }
            203 => {
                let (out, oa) = (self.arg(0), self.arg(1));
                let (root, n) = self.oa_name(oa);
                let n = if root == 0xFFFF_FFFD { format!("\\??\\{n}") } else { n };
                match self.k.links.get(&n.to_ascii_lowercase()).cloned() {
                    Some(t) => {
                        let o = self.object(Kind::Symlink, 0x10, None);
                        self.k.objects.get_mut(&o).unwrap().target = t;
                        let h = self.handle(o);
                        self.w32(out, h);
                        Ret(STATUS_SUCCESS, 2)
                    }
                    None => Ret(STATUS_OBJECT_NAME_NOT_FOUND, 2),
                }
            }
            205 | 225 => {
                let (h, p) = (self.arg(0), self.arg(1));
                let Some(e) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 2) };
                let old = self.set_event(e, 1);
                if ord == 205 {
                    self.w32(e + 4, 0);
                }
                if p != 0 {
                    self.w32(p, old);
                }
                Ret(STATUS_SUCCESS, 2)
            }
            206 => {
                // NtQueueApcThread(fil, routine, contexte, arg1, arg2)
                let (h, f, c, a, b) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4));
                match self.thread_handle(h) {
                    Some(t) => {
                        self.k.threads[t].apcs.push_back(Apc { kernel: 0, normal: f, ctx: c, arg1: a, arg2: b });
                        self.kick_apc(t);
                        Ret(STATUS_SUCCESS, 5)
                    }
                    None => Ret(STATUS_INVALID_HANDLE, 5),
                }
            }
            207 => self.query_dir(),
            208 => {
                // NtQueryDirectoryObject(h, tampon, longueur, recommencer, indice*, rendu*)
                let (h, buf, len, restart, ctx, out) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4), self.arg(5));
                let Some(o) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 6) };
                let dir = self.k.objects.get(&o).and_then(|x| x.name.clone()).unwrap_or_default().to_ascii_lowercase();
                let idx = if restart & 0xFF != 0 { 0 } else { self.r32(ctx) };
                let names: Vec<String> = self.k.links.keys().filter_map(|k| k.strip_prefix(&dir)?.strip_prefix('\\').map(|s| s.to_ascii_uppercase())).filter(|s| !s.contains('\\')).collect();
                match names.get(idx as usize) {
                    Some(n) if n.len() as u32 + 13 <= len => {
                        let p = buf + 12;
                        self.w16(buf, n.len() as u32);
                        self.w16(buf + 2, n.len() as u32 + 1);
                        self.w32(buf + 4, p);
                        self.w32(buf + 8, 0x626D_7953);
                        let n = n.clone();
                        self.cpu.mem.put_bytes(p, n.as_bytes());
                        self.w8(p + n.len() as u32, 0);
                        self.w32(ctx, idx + 1);
                        if out != 0 {
                            self.w32(out, n.len() as u32 + 13);
                        }
                        Ret(STATUS_SUCCESS, 6)
                    }
                    Some(_) => {
                        // Trop long pour le tampon : entrée sautée.
                        self.w32(ctx, idx + 1);
                        Ret(0xC000_0023, 6)
                    }
                    None => Ret(0x8000_001A, 6),
                }
            }
            209 => {
                let (h, out) = (self.arg(0), self.arg(1));
                let Some(e) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 2) };
                let (t, s) = (self.r8(e), self.r32(e + 4));
                self.w32(out, t);
                self.w32(out + 4, s);
                Ret(STATUS_SUCCESS, 2)
            }
            210 => {
                // NtQueryFullAttributesFile(oa, FILE_NETWORK_OPEN_INFORMATION*)
                let (oa, out) = (self.arg(0), self.arg(1));
                let (root, n) = self.oa_name(oa);
                let Some((v, p)) = self.resolve(root, &n) else { return Ret(STATUS_OBJECT_PATH_NOT_FOUND, 2) };
                match v.stat(&p) {
                    Some(e) => {
                        for k in 0..4 {
                            self.w64(out + 8 * k, BOOT_TIME);
                        }
                        self.w64(out + 32, e.size.next_multiple_of(2048));
                        self.w64(out + 40, e.size);
                        self.w32(out + 48, if e.dir { 0x10 } else { 0x80 } | if v.read_only() { 1 } else { 0 });
                        self.w32(out + 52, 0);
                        Ret(STATUS_SUCCESS, 2)
                    }
                    None => Ret(STATUS_OBJECT_NAME_NOT_FOUND, 2),
                }
            }
            211 => {
                let (h, io, buf, len, class) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4));
                let Some(o) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 5) };
                let (s, n) = self.query_file(o, buf, len, class);
                self.iosb(io, s, n);
                Ret(s, 5)
            }
            213 => {
                let (h, out) = (self.arg(0), self.arg(1));
                let Some(m) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 2) };
                let kt = self.k.threads[self.k.cur].kt;
                let (s, own, ab) = (self.r32(m + 4), self.r32(m + 0x18), self.r8(m + 0x1C));
                self.w32(out, s);
                self.w8(out + 4, (own == kt) as u32);
                self.w8(out + 5, ab);
                Ret(STATUS_SUCCESS, 2)
            }
            214 => {
                let (h, out) = (self.arg(0), self.arg(1));
                let Some(m) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 2) };
                let (s, l) = (self.r32(m + 4), self.r32(m + 0x10));
                self.w32(out, s);
                self.w32(out + 4, l);
                Ret(STATUS_SUCCESS, 2)
            }
            215 => {
                let (h, s, out) = (self.arg(0), self.arg(1), self.arg(2));
                let Some(o) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 3) };
                let t = self.k.objects.get(&o).map(|x| x.target.clone()).unwrap_or_default();
                let (cap, p) = (self.r16(s + 2), self.r32(s + 4));
                let n = (t.len() as u32).min(cap);
                self.cpu.mem.put_bytes(p, &t.as_bytes()[..n as usize]);
                self.w16(s, n);
                if out != 0 {
                    self.w32(out, t.len() as u32);
                }
                Ret(if t.len() as u32 > cap { 0xC000_0023 } else { STATUS_SUCCESS }, 3)
            }
            216 => {
                let (h, out) = (self.arg(0), self.arg(1));
                let Some(t) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 2) };
                let now = now100(self.cpu);
                let due = self.k.timers.iter().find(|x| x.addr == t).map(|x| x.due);
                let s = self.r32(t + 4);
                self.w64(out, due.map_or(0, |d| d.saturating_sub(now)));
                self.w32(out + 8, s);
                Ret(STATUS_SUCCESS, 2)
            }
            218 => {
                // NtQueryVolumeInformationFile(h, iosb, tampon, longueur, classe)
                let (io, buf, len, class) = (self.arg(1), self.arg(2), self.arg(3), self.arg(4));
                let h = self.arg(0);
                let ro = self.by_handle(h).and_then(|o| self.k.files.get(&o)).is_some_and(|f| f.volume.read_only());
                let v: Vec<u8> = match class {
                    1 => {
                        let mut v = BOOT_TIME.to_le_bytes().to_vec();
                        v.extend(0x1234_5678u32.to_le_bytes());
                        v.extend([0; 8]);
                        v
                    }
                    3 => {
                        let (total, free, spu, bps): (u64, u64, u32, u32) = if ro { (0x36_0000, 0, 1, 2048) } else { (0x4_E000, 0x4_0000, 32, 512) };
                        let mut v = total.to_le_bytes().to_vec();
                        v.extend(free.to_le_bytes());
                        v.extend(spu.to_le_bytes());
                        v.extend(bps.to_le_bytes());
                        v
                    }
                    4 => [if ro { 2u32 } else { 7 }, 0].iter().flat_map(|x| x.to_le_bytes()).collect(),
                    5 => {
                        let n: &[u8] = if ro { b"XDVDFS" } else { b"FATX" };
                        let mut v = vec![0; 4];
                        v.extend(42u32.to_le_bytes());
                        v.extend((n.len() as u32).to_le_bytes());
                        v.extend(n);
                        v
                    }
                    _ => return Ret(STATUS_INVALID_PARAMETER, 5),
                };
                let n = v.len().min(len as usize);
                self.cpu.mem.put_bytes(buf, &v[..n]);
                self.iosb(io, STATUS_SUCCESS, n as u32);
                Ret(STATUS_SUCCESS, 5)
            }
            76 => Ret(STATUS_SUCCESS, 5),
            219 => self.read_file(),
            236 => self.write_file(),
            220 | 237 => {
                // Lecture / écriture dispersée : tableau de pages de 4 Ko.
                let (h, ev, apc, ctx, io, seg, len, off) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4), self.arg(5), self.arg(6), self.arg(7));
                let Some(o) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 8) };
                let mut pos = if off != 0 { self.r64(off) } else { self.k.files.get(&o).map_or(0, |f| f.pos) };
                let (mut done, mut k) = (0, 0);
                while done < len {
                    let page = self.r32(seg + 8 * k);
                    let n = 4096.min(len - done);
                    let d = if ord == 220 { Vec::new() } else { self.cpu.mem.bytes(page, n as usize) };
                    let Some(f) = self.k.files.get_mut(&o) else { break };
                    if ord == 220 {
                        let d = f.node.read(pos, n as usize);
                        self.cpu.mem.put_bytes(page, &d);
                        done += d.len() as u32;
                        if (d.len() as u32) < n {
                            break;
                        }
                    } else {
                        if !f.node.write(pos, &d) {
                            break;
                        }
                        done += n;
                    }
                    pos += n as u64;
                    k += 1;
                }
                let st = if done == 0 && len > 0 { STATUS_END_OF_FILE } else { STATUS_SUCCESS };
                Ret(self.io_done(o, ev, apc, ctx, io, st, done), 8)
            }
            221 => {
                let (h, p) = (self.arg(0), self.arg(1));
                let Some(m) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 2) };
                match self.release_mutant(m) {
                    Ok(v) => {
                        if p != 0 {
                            self.w32(p, v);
                        }
                        Ret(STATUS_SUCCESS, 2)
                    }
                    Err(e) => Ret(e, 2),
                }
            }
            222 => {
                let (h, n, p) = (self.arg(0), self.arg(1), self.arg(2));
                let Some(s) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 3) };
                match self.release_semaphore(s, n) {
                    Ok(v) => {
                        if p != 0 {
                            self.w32(p, v);
                        }
                        Ret(STATUS_SUCCESS, 3)
                    }
                    Err(e) => Ret(e, 3),
                }
            }
            224 | 231 => {
                let (h, p) = (self.arg(0), self.arg(1));
                let Some(t) = self.thread_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 2) };
                let old = if ord == 224 { self.resume_thread(t) } else { self.suspend(t) };
                if p != 0 {
                    self.w32(p, old);
                }
                self.ret(STATUS_SUCCESS, 2);
                if ord == 231 && t == self.k.cur {
                    self.switch();
                }
                Switched
            }
            226 => {
                let (h, io, buf, class) = (self.arg(0), self.arg(1), self.arg(2), self.arg(4));
                let Some(o) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 5) };
                let s = self.set_file(o, buf, class);
                self.iosb(io, s, 0);
                Ret(s, 5)
            }
            228 => Ret(STATUS_SUCCESS, 2),
            229 => {
                // NtSetTimerEx(h, échéance*, apc, mode, contexte, éveil, période, état*)
                let (h, p, f, c, period) = (self.arg(0), self.arg(1), self.arg(2), self.arg(4), self.arg(6));
                let Some(t) = self.by_handle(h) else { return Ret(STATUS_INVALID_HANDLE, 8) };
                let due = self.deadline(p);
                let cur = self.k.cur;
                self.set_timer(t, due, period, 0, (f != 0).then_some((cur, f, c)));
                Ret(STATUS_SUCCESS, 8)
            }
            230 => {
                // NtSignalAndWaitForSingleObjectEx(signal, attente, mode, alertable, délai)
                let (a, b, al, to) = (self.arg(0), self.arg(1), self.arg(3), self.arg(4));
                let Some(o) = self.by_handle(a) else { return Ret(STATUS_INVALID_HANDLE, 5) };
                match self.r8(o) {
                    T_MUTANT => {
                        let _ = self.release_mutant(o);
                    }
                    T_SEMAPHORE => {
                        let _ = self.release_semaphore(o, 1);
                    }
                    _ => {
                        self.set_event(o, 1);
                    }
                }
                self.wait_handle(b, to, al & 0xFF != 0, 5)
            }
            232 => Ret(0, 3),
            233 => {
                let (h, al, to) = (self.arg(0), self.arg(1), self.arg(2));
                self.wait_handle(h, to, al & 0xFF != 0, 3)
            }
            234 => {
                let (h, al, to) = (self.arg(0), self.arg(2), self.arg(3));
                self.wait_handle(h, to, al & 0xFF != 0, 4)
            }
            235 => {
                // NtWaitForMultipleObjectsEx(n, poignées, type, mode, alertable, délai)
                let (n, p, ty, al, to) = (self.arg(0), self.arg(1), self.arg(2), self.arg(4), self.arg(5));
                let mut objs = Vec::new();
                for k in 0..n.min(64) {
                    let h = self.r32(p + 4 * k);
                    match self.by_handle(h) {
                        Some(o) => objs.push(self.header(o)),
                        None => return Ret(STATUS_INVALID_HANDLE, 6),
                    }
                }
                self.wait(objs, ty == 0, to, al & 0xFF != 0, 6)
            }
            238 => {
                self.ret(STATUS_SUCCESS, 0);
                self.yield_now();
                Switched
            }
            // --- Ob ---
            239 => {
                // ObCreateObject(type, attributs, taille, objet*)
                let (n, out) = (self.arg(2), self.arg(3));
                let o = self.object(Kind::Other, n, None);
                self.w32(out, o);
                Ret(if o == 0 { STATUS_NO_MEMORY } else { STATUS_SUCCESS }, 4)
            }
            241 => {
                let (o, out) = (self.arg(0), self.arg(3));
                let h = self.handle(o);
                if out != 0 {
                    self.w32(out, h);
                }
                Ret(STATUS_SUCCESS, 4)
            }
            242 => Ret(0, 1),
            243 => {
                let (oa, out) = (self.arg(0), self.arg(3));
                let (_, n) = self.oa_name(oa);
                let o = self.k.objects.iter().find(|(_, o)| o.name.as_deref().is_some_and(|x| x.eq_ignore_ascii_case(&n))).map(|(a, _)| *a);
                match o {
                    Some(o) => {
                        self.reference(o);
                        let h = self.handle(o);
                        self.w32(out, h);
                        Ret(STATUS_SUCCESS, 4)
                    }
                    None => Ret(STATUS_OBJECT_NAME_NOT_FOUND, 4),
                }
            }
            244 => {
                let (o, out) = (self.arg(0), self.arg(2));
                self.reference(o);
                let h = self.handle(o);
                self.w32(out, h);
                Ret(STATUS_SUCCESS, 3)
            }
            246 => {
                let (h, out) = (self.arg(0), self.arg(2));
                match self.by_handle(h) {
                    Some(o) => {
                        self.reference(o);
                        self.w32(out, o);
                        Ret(STATUS_SUCCESS, 3)
                    }
                    None => {
                        self.w32(out, 0);
                        Ret(STATUS_INVALID_HANDLE, 3)
                    }
                }
            }
            247 => {
                let (s, out) = (self.arg(0), self.arg(4));
                let n = self.ansi(s);
                let o = self.k.objects.iter().find(|(_, o)| o.name.as_deref().is_some_and(|x| x.eq_ignore_ascii_case(&n))).map(|(a, _)| *a);
                match o {
                    Some(o) => {
                        self.reference(o);
                        self.w32(out, o);
                        Ret(STATUS_SUCCESS, 5)
                    }
                    None => Ret(STATUS_OBJECT_NAME_NOT_FOUND, 5),
                }
            }
            248 => {
                let o = self.arg(0);
                self.reference(o);
                Ret(STATUS_SUCCESS, 2)
            }
            250 => {
                self.dereference(ecx);
                Ret(0, 0)
            }
            251 => {
                self.reference(ecx);
                Ret(0, 0)
            }
            252 => Ret(0, 1),
            253 => Ret(0, 2),
            // --- Ps ---
            254 => {
                // PsCreateSystemThread(poignée*, id*, routine, contexte, débogueur)
                let (out, id, f, c) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3));
                let t = self.create_thread(0, 0x3000, 0, f, c, false, 0);
                self.thread_out(t, out, id);
                Ret(STATUS_SUCCESS, 5)
            }
            255 => {
                // PsCreateSystemThreadEx(poignée*, ext, pile, données locales, id*, routine, contexte, suspendu, dbg, système)
                let a: Vec<u32> = (0..10).map(|k| self.arg(k)).collect();
                let t = self.create_thread(a[1], a[2], a[3], a[5], a[6], a[7] & 0xFF != 0, a[9]);
                self.thread_out(t, a[0], a[4]);
                let kt = self.k.threads[t].kt;
                let id = self.k.threads[t].id;
                for r in self.k.notify.clone() {
                    self.call_guest(r, &[kt, id, 1]);
                }
                Ret(STATUS_SUCCESS, 10)
            }
            256 => {
                let p = self.arg(0);
                let n = self.k.threads.iter().filter(|t| t.state != State::Dead).count() as u32;
                let h = self.k.handles.len() as u32;
                self.w32(p + 4, n);
                self.w32(p + 8, h);
                Ret(STATUS_SUCCESS, 1)
            }
            257 => {
                let r = self.arg(0);
                self.k.notify.push(r);
                Ret(STATUS_SUCCESS, 1)
            }
            258 => {
                let s = self.arg(0);
                let cur = self.k.cur;
                self.end_thread(cur, s);
                Switched
            }
            // --- Rtl ---
            260 => {
                // RtlAnsiStringToUnicodeString(dst, src, allouer)
                let (d, s, al) = (self.arg(0), self.arg(1), self.arg(2));
                let t = self.ansi(s);
                let n = t.len() as u32;
                if al & 0xFF != 0 {
                    let p = self.pool_alloc(2 * n + 2);
                    self.w32(d + 4, p);
                    self.w16(d + 2, 2 * n + 2);
                }
                let (cap, p) = (self.r16(d + 2), self.r32(d + 4));
                if 2 * n > cap {
                    return Ret(0x8000_0005, 3);
                }
                for (k, b) in t.bytes().enumerate() {
                    self.w16(p + 2 * k as u32, b as u32);
                }
                if 2 * n + 2 <= cap {
                    self.w16(p + 2 * n, 0);
                }
                self.w16(d, 2 * n);
                Ret(STATUS_SUCCESS, 3)
            }
            308 => {
                let (d, s, al) = (self.arg(0), self.arg(1), self.arg(2));
                let t = self.unicode(s);
                let n = t.len() as u32;
                if al & 0xFF != 0 {
                    let p = self.pool_alloc(n + 1);
                    self.w32(d + 4, p);
                    self.w16(d + 2, n + 1);
                }
                let (cap, p) = (self.r16(d + 2), self.r32(d + 4));
                if n > cap {
                    return Ret(0x8000_0005, 3);
                }
                for (k, b) in t.iter().enumerate() {
                    self.w8(p + k as u32, if *b < 256 { *b as u32 } else { b'?' as u32 });
                }
                if n < cap {
                    self.w8(p + n, 0);
                }
                self.w16(d, n);
                Ret(STATUS_SUCCESS, 3)
            }
            261 | 262 => {
                let (d, s) = (self.arg(0), self.arg(1));
                let (n, p) = (self.r16(s), self.r32(s + 4));
                let (len, cap, q) = (self.r16(d), self.r16(d + 2), self.r32(d + 4));
                if len + n > cap {
                    return Ret(0xC000_0023, 2);
                }
                let b = self.cpu.mem.bytes(p, n as usize);
                self.cpu.mem.put_bytes(q + len, &b);
                self.w16(d, len + n);
                Ret(STATUS_SUCCESS, 2)
            }
            263 => {
                let (d, p) = (self.arg(0), self.arg(1));
                let mut n = 0;
                while p != 0 && self.r16(p + n) != 0 {
                    n += 2;
                }
                let (len, cap, q) = (self.r16(d), self.r16(d + 2), self.r32(d + 4));
                if len + n > cap {
                    return Ret(0xC000_0023, 2);
                }
                let b = self.cpu.mem.bytes(p, n as usize);
                self.cpu.mem.put_bytes(q + len, &b);
                self.w16(d, len + n);
                Ret(STATUS_SUCCESS, 2)
            }
            264 => {
                let (a, f, l, m) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3));
                let (a, f, m) = (self.cstr(a), self.cstr(f), self.cstr(m));
                self.k.debug.push_str(&format!("assertion « {a} » {f}:{l} {m}\n"));
                Ret(0, 4)
            }
            265 => {
                let c = self.arg(0);
                let sp = self.cpu.r[ESP];
                let eip = self.r32(sp);
                let (e0, s0) = (self.cpu.eip, sp);
                self.cpu.eip = eip;
                self.cpu.r[ESP] = sp + 8;
                self.write_context(c);
                self.cpu.eip = e0;
                self.cpu.r[ESP] = s0;
                Ret(0, 1)
            }
            266 => Ret(0, 4),
            319 => Ret(0, 3),
            267 => {
                // RtlCharToInteger(chaîne, base, valeur*)
                let (s, base, out) = (self.arg(0), self.arg(1), self.arg(2));
                let t = self.cstr(s);
                let v = parse_int(&t, base);
                self.w32(out, v);
                Ret(STATUS_SUCCESS, 3)
            }
            268 => {
                let (a, b, n) = (self.arg(0), self.arg(1), self.arg(2));
                let mut k = 0;
                while k < n && self.r8(a.wrapping_add(k)) == self.r8(b.wrapping_add(k)) {
                    k += 1;
                }
                Ret(k, 3)
            }
            269 => {
                let (a, n, v) = (self.arg(0), self.arg(1), self.arg(2));
                let mut k = 0;
                while k < n && self.r32(a + k) == v {
                    k += 4;
                }
                Ret(k, 3)
            }
            270 | 279 => {
                let (a, b, ci) = (self.arg(0), self.arg(1), self.arg(2));
                let (mut x, mut y) = (self.ansi(a), self.ansi(b));
                if ci & 0xFF != 0 {
                    x = x.to_ascii_uppercase();
                    y = y.to_ascii_uppercase();
                }
                Ret(if ord == 279 { (x == y) as u32 } else { compare(x.bytes().map(|c| c as u32), y.bytes().map(|c| c as u32)) }, 3)
            }
            271 | 280 => {
                let (a, b, ci) = (self.arg(0), self.arg(1), self.arg(2));
                let (mut x, mut y) = (self.unicode(a), self.unicode(b));
                if ci & 0xFF != 0 {
                    x.iter_mut().for_each(|c| *c = upper(*c));
                    y.iter_mut().for_each(|c| *c = upper(*c));
                }
                Ret(if ord == 280 { (x == y) as u32 } else { compare(x.into_iter().map(|c| c as u32), y.into_iter().map(|c| c as u32)) }, 3)
            }
            272 | 273 => {
                let (d, s) = (self.arg(0), self.arg(1));
                if s == 0 {
                    self.w16(d, 0);
                    return Ret(0, 2);
                }
                let cap = self.r16(d + 2);
                let n = self.r16(s).min(cap);
                let (p, q) = (self.r32(s + 4), self.r32(d + 4));
                let b = self.cpu.mem.bytes(p, n as usize);
                self.cpu.mem.put_bytes(q, &b);
                self.w16(d, n);
                Ret(0, 2)
            }
            274 => {
                let (d, s) = (self.arg(0), self.arg(1));
                let mut n = 0;
                while self.r16(s + n) != 0 {
                    n += 2;
                }
                let p = self.pool_alloc(n + 2);
                let b = self.cpu.mem.bytes(s, n as usize + 2);
                self.cpu.mem.put_bytes(p, &b);
                self.w16(d, n);
                self.w16(d + 2, n + 2);
                self.w32(d + 4, p);
                Ret(1, 2)
            }
            275 | 313 => {
                let c = self.arg(0) as u16;
                Ret(if ord == 275 { lower(c) } else { upper(c) } as u32, 1)
            }
            276 | 314 => {
                let (d, s, al) = (self.arg(0), self.arg(1), self.arg(2));
                let t = self.unicode(s);
                if al & 0xFF != 0 {
                    let p = self.pool_alloc(2 * t.len() as u32 + 2);
                    self.w32(d + 4, p);
                    self.w16(d + 2, 2 * t.len() as u32);
                }
                let p = self.r32(d + 4);
                for (k, c) in t.iter().enumerate() {
                    self.w16(p + 2 * k as u32, if ord == 276 { lower(*c) } else { upper(*c) } as u32);
                }
                self.w16(d, 2 * t.len() as u32);
                Ret(STATUS_SUCCESS, 3)
            }
            277 | 278 => {
                let c = self.arg(0);
                self.enter_cs(c, true, 1)
            }
            306 => {
                let c = self.arg(0);
                self.enter_cs(c, false, 1)
            }
            294 => {
                let c = self.arg(0);
                self.leave_cs(c);
                Ret(0, 1)
            }
            295 => {
                let c = self.arg(0);
                self.leave_cs(c);
                Ret(0, 1)
            }
            291 => {
                let c = self.arg(0);
                self.init_header(c, T_SYNC_EVENT, 4, 0);
                self.w32(c + 0x10, !0);
                self.w32(c + 0x14, 0);
                self.w32(c + 0x18, 0);
                Ret(0, 1)
            }
            281 => {
                // RtlExtendedIntegerMultiply(64 bits, 32 bits)
                let v = self.arg(0) as u64 | (self.arg(1) as u64) << 32;
                let m = self.arg(2) as i32 as i64 as u64;
                Ret64(v.wrapping_mul(m), 3)
            }
            282 => {
                let v = self.arg(0) as u64 | (self.arg(1) as u64) << 32;
                let (d, r) = (self.arg(2), self.arg(3));
                if d == 0 {
                    return Ret64(0, 4);
                }
                if r != 0 {
                    self.w32(r, (v % d as u64) as u32);
                }
                Ret64(v / d as u64, 4)
            }
            283 => {
                // RtlExtendedMagicDivide(64 bits, multiplicateur 64 bits, décalage)
                let v = (self.arg(0) as u64 | (self.arg(1) as u64) << 32) as i64;
                let m = self.arg(2) as u64 | (self.arg(3) as u64) << 32;
                let s = self.arg(4) & 63;
                let q = ((v.unsigned_abs() as u128 * m as u128) >> 64) as u64 >> s;
                Ret64(if v < 0 { (q as i64).wrapping_neg() as u64 } else { q }, 5)
            }
            284 => {
                let (a, n, v) = (self.arg(0), self.arg(1), self.arg(2));
                let b = vec![v as u8; n as usize];
                self.cpu.mem.put_bytes(a, &b);
                Ret(0, 3)
            }
            285 => {
                let (a, n, v) = (self.arg(0), self.arg(1), self.arg(2));
                for k in (0..n & !3).step_by(4) {
                    self.w32(a + k, v);
                }
                Ret(0, 3)
            }
            286 | 287 => {
                let s = self.arg(0);
                let p = self.r32(s + 4);
                self.pool_release(p);
                self.w32(s, 0);
                self.w32(s + 4, 0);
                Ret(0, 1)
            }
            288 => {
                let (a, b) = (self.arg(0), self.arg(1));
                self.w32(a, 0);
                self.w32(b, 0);
                Ret(0, 2)
            }
            289 => {
                let (d, s) = (self.arg(0), self.arg(1));
                self.ansi_string(d, s);
                Ret(0, 2)
            }
            290 => {
                let (d, s) = (self.arg(0), self.arg(1));
                let mut n = 0;
                while s != 0 && self.r16(s + n) != 0 {
                    n += 2;
                }
                self.w16(d, n);
                self.w16(d + 2, if s == 0 { 0 } else { n + 2 });
                self.w32(d + 4, s);
                Ret(0, 2)
            }
            292 | 293 => {
                let (v, base) = (self.arg(0), self.arg(1));
                let t = radix(v, if base == 0 { 10 } else { base });
                if ord == 292 {
                    let (len, p) = (self.arg(2), self.arg(3));
                    if t.len() as u32 > len {
                        return Ret(0xC000_0023, 4);
                    }
                    self.cpu.mem.put_bytes(p, t.as_bytes());
                    if (t.len() as u32) < len {
                        self.w8(p + t.len() as u32, 0);
                    }
                    Ret(STATUS_SUCCESS, 4)
                } else {
                    let d = self.arg(2);
                    let (cap, p) = (self.r16(d + 2), self.r32(d + 4));
                    if 2 * t.len() as u32 > cap {
                        return Ret(0x8000_0005, 3);
                    }
                    for (k, b) in t.bytes().enumerate() {
                        self.w16(p + 2 * k as u32, b as u32);
                    }
                    self.w16(d, 2 * t.len() as u32);
                    Ret(STATUS_SUCCESS, 3)
                }
            }
            309 => {
                let (s, base, out) = (self.arg(0), self.arg(1), self.arg(2));
                let t: String = self.unicode(s).iter().map(|&c| c as u8 as char).collect();
                let v = parse_int(&t, base);
                self.w32(out, v);
                Ret(STATUS_SUCCESS, 3)
            }
            296 | 316 => {
                let c = self.arg(0) as u8;
                Ret(if ord == 296 { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() } as u32, 1)
            }
            317 => {
                let (d, s) = (self.arg(0), self.arg(1));
                let cap = self.r16(d + 2);
                let n = self.r16(s).min(cap);
                let (p, q) = (self.r32(s + 4), self.r32(d + 4));
                let b = self.cpu.mem.bytes(p, n as usize).to_ascii_uppercase();
                self.cpu.mem.put_bytes(q, &b);
                self.w16(d, n);
                Ret(0, 2)
            }
            297 => Ret(0, 2),
            298 => {
                let (d, s, n) = (self.arg(0), self.arg(1), self.arg(2));
                let b = self.cpu.mem.bytes(s, n as usize);
                self.cpu.mem.put_bytes(d, &b);
                Ret(0, 3)
            }
            320 => {
                let (d, n) = (self.arg(0), self.arg(1));
                let b = vec![0; n as usize];
                self.cpu.mem.put_bytes(d, &b);
                Ret(0, 2)
            }
            299 => {
                // RtlMultiByteToUnicodeN(dst, max, rendu*, src, n)
                let (d, max, out, s, n) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4));
                let k = n.min(max / 2);
                for i in 0..k {
                    let b = self.r8(s + i);
                    self.w16(d + 2 * i, b);
                }
                if out != 0 {
                    self.w32(out, 2 * k);
                }
                Ret(STATUS_SUCCESS, 5)
            }
            300 => {
                let (out, n) = (self.arg(0), self.arg(2));
                self.w32(out, 2 * n);
                Ret(STATUS_SUCCESS, 3)
            }
            310 | 315 => {
                let (d, max, out, s, n) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3), self.arg(4));
                let k = (n / 2).min(max);
                for i in 0..k {
                    let mut c = self.r16(s + 2 * i) as u16;
                    if ord == 315 {
                        c = upper(c);
                    }
                    self.w8(d + i, if c < 256 { c as u32 } else { b'?' as u32 });
                }
                if out != 0 {
                    self.w32(out, k);
                }
                Ret(STATUS_SUCCESS, 5)
            }
            311 => {
                let (out, n) = (self.arg(0), self.arg(2));
                self.w32(out, n / 2);
                Ret(STATUS_SUCCESS, 3)
            }
            301 => Ret(dos_error(self.arg(0)), 1),
            302 => {
                let r = self.arg(0);
                self.raise_record(r);
                Switched
            }
            304 => {
                // RtlTimeFieldsToTime(champs, temps*)
                let (f, out) = (self.arg(0), self.arg(1));
                let g: Vec<u64> = (0..7).map(|k| self.r16(f + 2 * k) as u64).collect();
                let days = days_from_civil(g[0] as i64, g[1] as i64, g[2] as i64) + 134_774;
                let t = ((days as u64 * 86400 + g[3] * 3600 + g[4] * 60 + g[5]) * 1000 + g[6]) * 10_000;
                self.w64(out, t);
                Ret(1, 2)
            }
            305 => {
                let (p, f) = (self.arg(0), self.arg(1));
                let t = self.r64(p);
                let ms = t / 10_000;
                let days = (ms / 86_400_000) as i64;
                let (y, m, d) = civil_from_days(days - 134_774);
                let r = ms % 86_400_000;
                for (k, v) in [y as u32, m as u32, d as u32, (r / 3_600_000) as u32, (r / 60_000 % 60) as u32, (r / 1000 % 60) as u32, (r % 1000) as u32, ((days + 1) % 7) as u32].into_iter().enumerate() {
                    self.w16(f + 2 * k as u32, v);
                }
                Ret(0, 2)
            }
            307 => Ret(ecx.swap_bytes(), 0),
            318 => Ret((ecx as u16).swap_bytes() as u32, 0),
            312 => {
                // RtlUnwind(cadre, adresse, enregistrement, valeur)
                let (f, rec, v) = (self.arg(0), self.arg(2), self.arg(3));
                self.unwind(f, rec);
                Ret(v, 4)
            }
            327 | 328 => {
                let s = self.arg(0);
                let n = self.r32(s + 0x18);
                if ord == 327 {
                    if n == 0 {
                        let i = self.k.xbe.sections.iter().position(|x| x.header == s);
                        if let Some(i) = i {
                            self.load_section(i);
                        }
                    }
                    self.w32(s + 0x18, n + 1);
                } else if n > 0 {
                    self.w32(s + 0x18, n - 1);
                }
                Ret(STATUS_SUCCESS, 1)
            }
            329..=334 => Ret(0, 3),
            // --- Xc ---
            335 => {
                let c = self.arg(0);
                self.k.sha.insert(c, crypto::Sha1::default());
                Ret(0, 1)
            }
            336 => {
                let (c, p, n) = (self.arg(0), self.arg(1), self.arg(2));
                let d = self.cpu.mem.bytes(p, n as usize);
                self.k.sha.entry(c).or_default().update(&d);
                Ret(0, 3)
            }
            337 => {
                let (c, out) = (self.arg(0), self.arg(1));
                let h = self.k.sha.remove(&c).unwrap_or_default().finish();
                self.cpu.mem.put_bytes(out, &h);
                Ret(0, 2)
            }
            338 => {
                let (c, n, k) = (self.arg(0), self.arg(1), self.arg(2));
                let key = self.cpu.mem.bytes(k, n.max(1) as usize);
                let mut s: Vec<u8> = (0..=255).collect();
                let mut j = 0usize;
                for i in 0..256 {
                    j = (j + s[i] as usize + key[i % key.len()] as usize) & 255;
                    s.swap(i, j);
                }
                s.extend([0, 0]);
                self.cpu.mem.put_bytes(c, &s);
                Ret(0, 3)
            }
            339 => {
                let (c, n, p) = (self.arg(0), self.arg(1), self.arg(2));
                let mut s = self.cpu.mem.bytes(c, 258);
                let mut d = self.cpu.mem.bytes(p, n as usize);
                let (mut i, mut j) = (s[256] as usize, s[257] as usize);
                for b in d.iter_mut() {
                    i = (i + 1) & 255;
                    j = (j + s[i] as usize) & 255;
                    s.swap(i, j);
                    *b ^= s[(s[i] as usize + s[j] as usize) & 255];
                }
                s[256] = i as u8;
                s[257] = j as u8;
                self.cpu.mem.put_bytes(c, &s);
                self.cpu.mem.put_bytes(p, &d);
                Ret(0, 3)
            }
            340 => {
                let a: Vec<u32> = (0..7).map(|k| self.arg(k)).collect();
                let key = self.cpu.mem.bytes(a[0], a[1] as usize);
                let x = self.cpu.mem.bytes(a[2], a[3] as usize);
                let y = if a[4] != 0 { self.cpu.mem.bytes(a[4], a[5] as usize) } else { Vec::new() };
                let h = crypto::hmac(&key, &[&x, &y]);
                self.cpu.mem.put_bytes(a[6], &h);
                Ret(0, 7)
            }
            341..=351 => {
                // Clé publique, DES, exponentiation : non fournis.
                let n = [3, 3, 1, 3, 5, 2, 3, 5, 7, 2, 2][(ord - 341) as usize];
                *self.k.unknown.entry(ord).or_default() += 1;
                Ret(0, n)
            }
            352 => {
                let (a, b, c) = (self.arg(0), self.arg(1), self.arg(2));
                let (a, b, c) = (self.cstr(a), self.cstr(b), self.cstr(c));
                self.halt(format!("RtlRip {a} {b} {c}"));
                Switched
            }
            358 => Ret(0, 0),
            361 | 362 | 363 | 364 => {
                // RtlSnprintf(d, n, fmt, …), RtlSprintf(d, fmt, …), RtlVsnprintf(d, n, fmt, liste), RtlVsprintf
                let sp = self.cpu.r[ESP];
                let d = self.arg(0);
                let (n, f, args) = match ord {
                    361 => (self.arg(1), self.arg(2), sp + 16),
                    362 => (u32::MAX, self.arg(1), sp + 12),
                    363 => (self.arg(1), self.arg(2), self.arg(3)),
                    _ => (u32::MAX, self.arg(1), self.arg(2)),
                };
                let fmt = self.cstr(f);
                let s = self.format(&fmt, args);
                let k = (s.len() as u32).min(n);
                let b: Vec<u8> = s.chars().map(|c| c as u8).take(k as usize).collect();
                self.cpu.mem.put_bytes(d, &b);
                if k < n {
                    self.w8(d + k, 0);
                }
                Ret(s.len() as u32, 0)
            }
            365 => Ret(0, 0),
            366 => Ret(0, 1),
            _ => {
                *self.k.unknown.entry(ord).or_default() += 1;
                self.halt(format!("fonction du noyau {ord} ({}) non fournie", name(ord)));
                let _ = self.cpu.r[EAX];
                Switched
            }
        }
    }

    fn unqueue(&mut self, q: u32) -> u32 {
        let e = self.r32(q + 0x10);
        let n = self.r32(e);
        self.w32(q + 0x10, n);
        self.w32(n + 4, q + 0x10);
        let c = self.r32(q + 4);
        self.w32(q + 4, c.wrapping_sub(1));
        e
    }
    fn due_arg(&mut self, n: u32) -> u64 {
        let v = (self.arg(n) as u64 | (self.arg(n + 1) as u64) << 32) as i64;
        let now = now100(self.cpu);
        if v <= 0 {
            now.saturating_add(v.unsigned_abs())
        } else {
            (v as u64).saturating_sub(BOOT_TIME)
        }
    }
    fn thread_out(&mut self, t: usize, handle: u32, id: u32) {
        let kt = self.k.threads[t].kt;
        self.reference(kt);
        let h = self.handle(kt);
        self.w32(handle, h);
        if id != 0 {
            let v = self.k.threads[t].id;
            self.w32(id, v);
        }
    }
    /// RtlRaiseException(EXCEPTION_RECORD*).
    fn raise_record(&mut self, r: u32) {
        let (code, flags, n) = (self.r32(r), self.r32(r + 4), self.r32(r + 16).min(15));
        let p: Vec<u32> = (0..n).map(|k| self.r32(r + 20 + 4 * k)).collect();
        let eip = self.r32(self.cpu.r[ESP]);
        self.ret(0, 1);
        self.raise(code, flags, eip, &p);
    }
    fn alloc_virtual(&mut self) -> Act {
        // NtAllocateVirtualMemory(base*, bits, taille*, type, protection)
        let (pb, ps, ty, prot) = (self.arg(0), self.arg(2), self.arg(3), self.arg(4));
        let (mut base, mut size) = (self.r32(pb), self.r32(ps));
        if size == 0 || size > 0x7F00_0000 {
            return Act::Ret(STATUS_INVALID_PARAMETER, 5);
        }
        let inside = self.k.regions.range(..=base).next_back().is_some_and(|(b, s)| base != 0 && base < *b + *s);
        if ty & 0x2000 != 0 || !inside {
            if base == 0 {
                // Première place libre par blocs de 64 Ko.
                size = size.next_multiple_of(4096);
                let mut a = 0x0100_0000u32.max((self.k.xbe.base + self.k.xbe.image).next_multiple_of(0x10000));
                for (b, s) in &self.k.regions {
                    if a + size <= *b {
                        break;
                    }
                    a = a.max((b + s).next_multiple_of(0x10000));
                }
                if a.saturating_add(size) >= 0x7FFE_0000 {
                    return Act::Ret(STATUS_NO_MEMORY, 5);
                }
                base = a;
            } else {
                let b = base & !0xFFFF;
                size = (base - b + size).next_multiple_of(4096);
                base = b;
            }
            self.k.regions.insert(base, size);
        } else {
            let b = base & !0xFFF;
            size = (base - b + size).next_multiple_of(4096);
            base = b;
        }
        if ty & 0x1000 != 0 {
            let n = size / 4096;
            if !self.commit(base, n) {
                return Act::Ret(STATUS_NO_MEMORY, 5);
            }
            if prot & 0x66 != 0 {
                self.cpu.mem.protect(base, n as usize, prot & 0x44 != 0);
            }
        }
        self.w32(pb, base);
        self.w32(ps, size);
        Act::Ret(STATUS_SUCCESS, 5)
    }
    fn free_virtual(&mut self) -> Act {
        // NtFreeVirtualMemory(base*, taille*, type)
        let (pb, ps, ty) = (self.arg(0), self.arg(1), self.arg(2));
        let (base, size) = (self.r32(pb) & !0xFFF, self.r32(ps));
        if ty & 0x8000 != 0 {
            match self.k.regions.remove(&base) {
                Some(s) => {
                    self.decommit(base, s.div_ceil(4096));
                    self.w32(ps, s);
                    Act::Ret(STATUS_SUCCESS, 3)
                }
                None => Act::Ret(0xC000_009F, 3),
            }
        } else {
            let n = if size == 0 { self.k.regions.get(&base).copied().unwrap_or(0) } else { size };
            self.decommit(base, n.div_ceil(4096));
            Act::Ret(STATUS_SUCCESS, 3)
        }
    }
    pub fn load_section(&mut self, i: usize) {
        let s = self.k.xbe.sections[i].clone();
        let end = s.vaddr + s.vsize.max(s.raw_size);
        let page = s.vaddr & !0xFFF;
        self.commit(page, (end - page).div_ceil(4096));
        let n = s.raw_size.min(s.vsize) as usize;
        let d: Vec<u8> = self.k.xbe.data.get(s.raw as usize..s.raw as usize + n).unwrap_or(&[]).to_vec();
        self.cpu.mem.put_bytes(s.vaddr, &d);
        let z = vec![0u8; s.vsize as usize - d.len().min(s.vsize as usize)];
        self.cpu.mem.put_bytes(s.vaddr + d.len() as u32, &z);
    }
    /// Mise en forme printf (arguments en mémoire à `args`).
    pub fn format(&mut self, fmt: &str, args: u32) -> String {
        let mut out = String::new();
        let mut at = args;
        let c: Vec<char> = fmt.chars().collect();
        let mut i = 0;
        while i < c.len() {
            if c[i] != '%' {
                out.push(c[i]);
                i += 1;
                continue;
            }
            i += 1;
            let (mut left, mut zero, mut plus, mut alt) = (false, false, false, false);
            while i < c.len() && matches!(c[i], '-' | '0' | '+' | ' ' | '#') {
                match c[i] {
                    '-' => left = true,
                    '0' => zero = true,
                    '+' => plus = true,
                    '#' => alt = true,
                    _ => {}
                }
                i += 1;
            }
            let mut width = 0usize;
            let mut prec: Option<usize> = None;
            if i < c.len() && c[i] == '*' {
                width = self.r32(at) as usize;
                at += 4;
                i += 1;
            }
            while i < c.len() && c[i].is_ascii_digit() {
                width = width * 10 + c[i] as usize - 48;
                i += 1;
            }
            if i < c.len() && c[i] == '.' {
                i += 1;
                let mut p = 0;
                if i < c.len() && c[i] == '*' {
                    p = self.r32(at) as usize;
                    at += 4;
                    i += 1;
                }
                while i < c.len() && c[i].is_ascii_digit() {
                    p = p * 10 + c[i] as usize - 48;
                    i += 1;
                }
                prec = Some(p);
            }
            let mut wide = 0;
            while i < c.len() && matches!(c[i], 'l' | 'h' | 'w' | 'I' | 'L') {
                if c[i] == 'I' && c.get(i + 1) == Some(&'6') {
                    wide = 2;
                    i += 2;
                } else if c[i] == 'l' || c[i] == 'L' {
                    wide += 1;
                }
                i += 1;
            }
            let Some(&k) = c.get(i) else { break };
            i += 1;
            let mut s = match k {
                'd' | 'i' | 'u' | 'x' | 'X' | 'o' | 'p' => {
                    let v = if wide >= 2 {
                        let v = self.r64(at);
                        at += 8;
                        v
                    } else {
                        let v = self.r32(at);
                        at += 4;
                        if matches!(k, 'd' | 'i') {
                            v as i32 as i64 as u64
                        } else {
                            v as u64
                        }
                    };
                    let mut t = match k {
                        'd' | 'i' => (v as i64).unsigned_abs().to_string(),
                        'u' => v.to_string(),
                        'x' => format!("{v:x}"),
                        'o' => format!("{v:o}"),
                        'p' => format!("{v:08X}"),
                        _ => format!("{v:X}"),
                    };
                    if let Some(p) = prec {
                        while t.len() < p {
                            t.insert(0, '0');
                        }
                    }
                    if alt && matches!(k, 'x' | 'X') {
                        t = format!("0x{t}");
                    }
                    let neg = matches!(k, 'd' | 'i') && (v as i64) < 0;
                    if zero && !left && prec.is_none() {
                        while t.len() + (neg || plus) as usize + 1 <= width {
                            t.insert(0, '0');
                        }
                    }
                    if neg {
                        t.insert(0, '-');
                    } else if plus {
                        t.insert(0, '+');
                    }
                    t
                }
                's' | 'S' | 'Z' => {
                    let p = self.r32(at);
                    at += 4;
                    let t = match (k, wide) {
                        ('Z', 0) => self.ansi(p),
                        ('Z', _) => self.unicode(p).iter().map(|&c| c as u8 as char).collect(),
                        ('S', _) | (_, 1..) => {
                            let mut t = String::new();
                            let mut q = p;
                            while q != 0 {
                                let w = self.r16(q);
                                if w == 0 || t.len() > 4096 {
                                    break;
                                }
                                t.push(w as u8 as char);
                                q += 2;
                            }
                            t
                        }
                        _ if p == 0 => "(null)".into(),
                        _ => self.cstr(p),
                    };
                    match prec {
                        Some(p) => t.chars().take(p).collect(),
                        None => t,
                    }
                }
                'c' | 'C' => {
                    let v = self.r32(at);
                    at += 4;
                    (v as u8 as char).to_string()
                }
                'f' | 'e' | 'g' => {
                    let v = f64::from_bits(self.r64(at));
                    at += 8;
                    format!("{:.*}", prec.unwrap_or(6), v)
                }
                other => other.to_string(),
            };
            while s.chars().count() < width {
                if left {
                    s.push(' ');
                } else {
                    s.insert(0, ' ');
                }
            }
            out.push_str(&s);
        }
        out
    }
}

fn compare(a: impl Iterator<Item = u32>, b: impl Iterator<Item = u32>) -> u32 {
    match a.cmp(b) {
        std::cmp::Ordering::Less => !0,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}
fn upper(c: u16) -> u16 {
    char::from_u32(c as u32).map(|x| x.to_uppercase().next().unwrap() as u32).filter(|&x| x < 0x10000).map_or(c, |x| x as u16)
}
fn lower(c: u16) -> u16 {
    char::from_u32(c as u32).map(|x| x.to_lowercase().next().unwrap() as u32).filter(|&x| x < 0x10000).map_or(c, |x| x as u16)
}
fn radix(mut v: u32, base: u32) -> String {
    let mut s = String::new();
    loop {
        s.insert(0, char::from_digit(v % base, base.clamp(2, 36)).unwrap_or('0').to_ascii_uppercase());
        v /= base;
        if v == 0 {
            return s;
        }
    }
}
fn parse_int(t: &str, base: u32) -> u32 {
    let t = t.trim_start();
    let (neg, t) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let (base, t) = match (base, t.get(..2)) {
        (0, Some("0x")) => (16, &t[2..]),
        (0, Some("0o")) => (8, &t[2..]),
        (0, Some("0b")) => (2, &t[2..]),
        (0, _) => (10, t),
        (b, _) => (b.clamp(2, 36), t),
    };
    let v = t.chars().map_while(|c| c.to_digit(base)).fold(0u32, |a, d| a.wrapping_mul(base).wrapping_add(d));
    if neg {
        v.wrapping_neg()
    } else {
        v
    }
}
/// Jours depuis le 1er janvier 1970.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m, d)
}
/// Code d'erreur Win32 d'un état NT.
fn dos_error(s: u32) -> u32 {
    match s {
        0 => 0,
        STATUS_PENDING => 997,
        STATUS_TIMEOUT => 258,
        STATUS_USER_APC => 192,
        STATUS_NO_MORE_FILES => 18,
        0x8000_001A => 259,
        STATUS_NO_SUCH_FILE | STATUS_OBJECT_NAME_NOT_FOUND => 2,
        STATUS_OBJECT_PATH_NOT_FOUND | 0xC000_0039 => 3,
        STATUS_INVALID_HANDLE => 6,
        STATUS_NO_MEMORY | 0xC000_009A => 8,
        STATUS_ACCESS_DENIED | STATUS_FILE_IS_A_DIRECTORY => 5,
        STATUS_OBJECT_NAME_COLLISION => 183,
        STATUS_END_OF_FILE => 38,
        STATUS_INVALID_PARAMETER => 87,
        0xC000_0023 => 122,
        STATUS_MUTANT_NOT_OWNED => 288,
        STATUS_SEMAPHORE_LIMIT => 298,
        STATUS_NOT_A_DIRECTORY => 267,
        STATUS_CANCELLED => 995,
        0xC000_0043 => 32,
        0xC000_007F => 112,
        STATUS_NOT_IMPLEMENTED => 1,
        _ => 317,
    }
}

#[test]
fn dates() {
    assert_eq!(days_from_civil(1970, 1, 1), 0);
    for d in [0, 59, 12417, 20000, -134_774] {
        let (y, m, j) = civil_from_days(d);
        assert_eq!(days_from_civil(y, m, j), d);
    }
    assert_eq!(civil_from_days((BOOT_TIME / 864_000_000_000) as i64 - 134_774), (2003, 12, 30));
}
