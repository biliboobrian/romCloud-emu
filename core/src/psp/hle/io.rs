//! Fichiers : disque (disc0:, umd0:), carte mémoire (ms0: = dossier du jeu), dossier du programme (host0:).
use super::thread::{Rec, W};
use super::*;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

const BADF: u32 = 0x8002_0323;
const NOENT: u32 = 0x8001_0002;
const NODEV: u32 = 0x8002_0321;
const ASYNC_BUSY: u32 = 0x8002_0329;
const NO_ASYNC: u32 = 0x8002_032A;

#[derive(Clone, Debug)]
pub enum Op {
    Open(u32),
    Read(u32, u32),
    Write(u32, u32),
    Seek(i64, u32),
    Close,
    Ready(u64),
}

pub enum Kind {
    Host(fs::File),
    /// Zone du disque (secteur, taille) ; `raw` : positions en secteurs.
    Disc { lba: u32, size: u64, raw: bool },
    Std,
    /// Écritures oubliées (sorties des programmes d'essai).
    Null,
    /// Ouverture asynchrone qui n'a pas encore abouti.
    Pending(String, u32),
    Failed,
}

pub struct Fd {
    pub kind: Kind,
    pub pos: i64,
    pub flags: u32,
    pub op: Option<Op>,
    pub result: u64,
    pub done: bool,
    pub gen: u64,
    pub cb: (u32, u32),
    pub prio: u32,
    pub path: String,
}

pub struct DirEntry {
    pub name: String,
    pub dir: bool,
    pub size: u64,
    pub lba: u32,
    pub time: u64,
}

pub struct Io {
    pub fds: HashMap<u32, Fd>,
    pub dirs: HashMap<u32, (Vec<DirEntry>, usize, bool)>,
    pub gen: u64,
    pub screenshots: Vec<Vec<u32>>,
    pub trace: bool,
}
impl Io {
    pub fn new() -> Io {
        Io { fds: HashMap::new(), dirs: HashMap::new(), gen: 0, screenshots: Vec::new(), trace: std::env::var("PSP_IO").is_ok() }
    }
}

/// Emplacement d'un chemin du programme.
pub enum Loc {
    Host(PathBuf),
    Disc(String),
    Sector(u32, u64),
    /// Disque entier.
    Raw,
    Std,
    Null,
    Missing,
    NoDevice,
}

impl Psp {
    pub fn ms_root(&self) -> PathBuf {
        match &self.dir {
            Some(d) => d.join("ms0"),
            None => std::env::temp_dir().join("romcloud-psp-ms0"),
        }
    }
    /// Chemin sous `root`, sans en sortir ; casse ignorée.
    fn under(root: &std::path::Path, rest: &str) -> PathBuf {
        let mut parts: Vec<&str> = Vec::new();
        for p in rest.split(['/', '\\']) {
            match p {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                x => parts.push(x),
            }
        }
        let mut cur = root.to_path_buf();
        for p in parts {
            let next = cur.join(p);
            if next.exists() {
                cur = next;
                continue;
            }
            let found = fs::read_dir(&cur).ok().and_then(|d| d.flatten().find(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case(p)).map(|e| e.path()));
            cur = found.unwrap_or(next);
        }
        cur
    }
    pub fn locate(&self, path: &str) -> Loc {
        let full = if path.contains(':') {
            path.to_string()
        } else if path.starts_with('/') {
            let dev = self.k.cwd.split(':').next().unwrap_or("ms0");
            format!("{dev}:{path}")
        } else {
            format!("{}/{}", self.k.cwd, path)
        };
        let (dev, rest) = full.split_once(':').unwrap();
        let dev = dev.to_ascii_lowercase();
        match dev.as_str() {
            "ms0" | "fatms0" | "ms" | "fatms" => {
                // Programme lancé depuis un PBP : son dossier.
                if let Some(d) = &self.k.ms_boot {
                    let l = rest.trim_start_matches('/');
                    if let Some(r) = l.strip_prefix("PSP/GAME/HOMEBREW") {
                        return Loc::Host(Self::under(d, r));
                    }
                }
                Loc::Host(Self::under(&self.ms_root(), rest))
            }
            "host0" | "host" => {
                if rest.trim_start_matches('/').starts_with("__test") || rest.trim_start_matches('/').starts_with("__screenshot") {
                    return Loc::Null;
                }
                Loc::Host(Self::under(&self.k.host_dir, rest))
            }
            "disc0" | "umd0" | "umd1" | "umd" | "isofs" | "isofs0" => {
                if self.k.disc.is_none() {
                    return Loc::NoDevice;
                }
                let r = rest.trim_start_matches('/');
                if let Some(s) = r.to_ascii_lowercase().strip_prefix("sce_lbn") {
                    let hex = |t: &str| {
                        let t = t.trim_start_matches("0x");
                        let n: String = t.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
                        u64::from_str_radix(&n, 16).unwrap_or(0)
                    };
                    let (a, b) = s.split_once("_size").unwrap_or((s, "0"));
                    return Loc::Sector(hex(a) as u32, hex(b));
                }
                if r.is_empty() && dev != "disc0" {
                    return Loc::Raw;
                }
                Loc::Disc(r.to_string())
            }
            "tty0" | "stdout" => Loc::Std,
            "flash0" | "flash1" => Loc::Missing,
            _ => Loc::NoDevice,
        }
    }

    /// Ouvre ; rend le genre de fichier, ou l'erreur.
    fn io_open_kind(&mut self, path: &str, flags: u32) -> Result<Kind, u32> {
        match self.locate(path) {
            Loc::Std => Ok(Kind::Std),
            Loc::Null => Ok(Kind::Null),
            Loc::Missing => Err(NOENT),
            Loc::NoDevice => Err(NODEV),
            Loc::Sector(lba, size) => Ok(Kind::Disc { lba, size, raw: false }),
            Loc::Raw => {
                let size = self.k.disc.as_ref().unwrap().size / 2048;
                Ok(Kind::Disc { lba: 0, size, raw: true })
            }
            Loc::Disc(p) => {
                if flags & 2 != 0 {
                    return Err(0x8001_001E);
                }
                match self.k.disc.as_mut().unwrap().find(&p) {
                    Some(e) if !e.dir => Ok(Kind::Disc { lba: e.lba, size: e.size as u64, raw: false }),
                    _ => Err(NOENT),
                }
            }
            Loc::Host(p) => {
                if p.is_dir() {
                    return Err(if flags & 2 != 0 { 0x8001_0015 } else { NOENT });
                }
                let mut o = fs::OpenOptions::new();
                o.read(true);
                if flags & 2 != 0 {
                    o.write(true);
                    if flags & 0x200 != 0 {
                        o.create(true);
                        if let Some(d) = p.parent() {
                            if d == self.ms_root() {
                                let _ = fs::create_dir_all(d);
                            }
                        }
                    }
                    if flags & 0x400 != 0 {
                        o.truncate(true);
                    }
                    if flags & 0x800 != 0 && p.exists() {
                        return Err(0x8001_0011);
                    }
                }
                o.open(&p).map(Kind::Host).map_err(|_| NOENT)
            }
        }
    }

    fn new_fd(&mut self, kind: Kind, flags: u32, path: &str) -> u32 {
        let mut id = 3;
        while self.k.io.fds.contains_key(&id) || self.k.io.dirs.contains_key(&id) {
            id += 1;
        }
        if id >= 64 {
            return 0x8002_0320;
        }
        let fd = Fd { kind, pos: 0, flags, op: None, result: 0, done: false, gen: 0, cb: (0, 0), prio: u32::MAX, path: path.into() };
        self.k.io.fds.insert(id, fd);
        id
    }

    pub fn io_read(&mut self, id: u32, addr: u32, size: u32) -> u64 {
        let mem = self.mem;
        let Some(f) = self.k.io.fds.get_mut(&id) else { return BADF as i32 as i64 as u64 };
        if f.flags & 1 == 0 {
            return BADF as i32 as i64 as u64;
        }
        match &mut f.kind {
            Kind::Host(h) => {
                let buf = mem.slice(addr, size);
                let mut n = 0;
                let _ = h.seek(SeekFrom::Start(f.pos.max(0) as u64));
                while n < buf.len() {
                    match h.read(&mut buf[n..]) {
                        Ok(0) | Err(_) => break,
                        Ok(k) => n += k,
                    }
                }
                f.pos += n as i64;
                self.e.invalidate(addr, n as u32);
                n as u64
            }
            Kind::Disc { lba, size: total, raw } => {
                let unit = if *raw { 2048 } else { 1 };
                let n = (size as i64).min(*total as i64 - f.pos).max(0);
                let at = *lba as u64 * 2048 + f.pos as u64 * unit;
                let buf = mem.slice(addr, (n as u64 * unit) as u32);
                if let Some(d) = &mut self.k.disc {
                    d.read(at, buf);
                }
                f.pos += n;
                let len = buf.len() as u32;
                self.e.invalidate(addr, len);
                n as u64
            }
            _ => 0,
        }
    }
    pub fn io_write(&mut self, id: u32, addr: u32, size: u32) -> u64 {
        let mem = self.mem;
        if id == 1 || id == 2 {
            let d = mem.slice(addr, size).to_vec();
            if id == 1 {
                self.output.extend_from_slice(&d);
            }
            return size as u64;
        }
        let Some(f) = self.k.io.fds.get_mut(&id) else { return BADF as i32 as i64 as u64 };
        if f.flags & 2 == 0 {
            return BADF as i32 as i64 as u64;
        }
        match &mut f.kind {
            Kind::Host(h) => {
                if f.flags & 0x100 != 0 {
                    f.pos = h.seek(SeekFrom::End(0)).unwrap_or(0) as i64;
                }
                let _ = h.seek(SeekFrom::Start(f.pos.max(0) as u64));
                let d = mem.slice(addr, size);
                let _ = h.write_all(d);
                f.pos += d.len() as i64;
                d.len() as u64
            }
            Kind::Std => {
                let d = mem.slice(addr, size).to_vec();
                self.output.extend_from_slice(&d);
                size as u64
            }
            _ => size as u64,
        }
    }
    pub fn io_seek(&mut self, id: u32, off: i64, whence: u32) -> u64 {
        let Some(f) = self.k.io.fds.get_mut(&id) else { return BADF as i32 as i64 as u64 };
        let end = match &f.kind {
            Kind::Host(h) => h.metadata().map(|m| m.len() as i64).unwrap_or(0),
            Kind::Disc { size, .. } => *size as i64,
            _ => 0,
        };
        let p = match whence {
            0 => off,
            1 => f.pos + off,
            2 => end + off,
            _ => return 0x8001_0016u32 as i32 as i64 as u64,
        };
        if p < 0 {
            return 0x8001_0016u32 as i32 as i64 as u64;
        }
        f.pos = p;
        p as u64
    }

    fn io_exec(&mut self, id: u32, op: Op) -> u64 {
        match op {
            Op::Open(_) => {
                let Some(f) = self.k.io.fds.get_mut(&id) else { return 0 };
                let Kind::Pending(path, flags) = std::mem::replace(&mut f.kind, Kind::Failed) else { return 0 };
                match self.io_open_kind(&path, flags) {
                    Ok(k) => {
                        self.k.io.fds.get_mut(&id).unwrap().kind = k;
                        id as u64
                    }
                    Err(e) => e as i32 as i64 as u64,
                }
            }
            Op::Read(a, n) => self.io_read(id, a, n),
            Op::Write(a, n) => self.io_write(id, a, n),
            Op::Seek(o, w) => self.io_seek(id, o, w),
            Op::Close => 0,
            Op::Ready(v) => v,
        }
    }

    /// Opération asynchrone : exécutée à son échéance.
    fn io_start(&mut self, id: u32, op: Op) {
        if let (Op::Read(_, n), Some(f), Some(d)) = (&op, self.k.io.fds.get(&id), self.k.disc.as_mut()) {
            if let Kind::Disc { lba, raw, .. } = f.kind {
                let unit = if raw { 2048 } else { 1 };
                d.prefetch(lba as u64 * 2048 + f.pos.max(0) as u64 * unit, *n as u64 * unit);
            }
        }
        let us = match &op {
            Op::Read(_, n) | Op::Write(_, n) => 100 + (*n as u64) / 20,
            _ => 100,
        };
        self.k.io.gen += 1;
        let gen = self.k.io.gen;
        let Some(f) = self.k.io.fds.get_mut(&id) else { return };
        f.op = Some(op);
        f.done = false;
        f.gen = gen;
        self.schedule_us(us, Ev::Io(id, gen));
    }
    pub fn io_done(&mut self, id: u32, gen: u64) {
        let op = match self.k.io.fds.get_mut(&id) {
            Some(f) if f.gen == gen && !f.done => f.op.clone(),
            _ => return,
        };
        let Some(op) = op else { return };
        let r = self.io_exec(id, op);
        let Some(f) = self.k.io.fds.get_mut(&id) else { return };
        f.result = r;
        f.done = true;
        let (cb, arg) = f.cb;
        if cb != 0 {
            self.notify_callback(cb, arg);
        }
        self.io_process(id);
    }
    /// Résultat pris : l'opération est oubliée (et le fichier fermé s'il le faut).
    fn io_collect(&mut self, id: u32) -> u64 {
        let Some(f) = self.k.io.fds.get_mut(&id) else { return 0 };
        let op = f.op.take();
        f.done = false;
        let r = f.result;
        let close = matches!(op, Some(Op::Close)) || matches!(f.kind, Kind::Failed);
        if close {
            self.k.io.fds.remove(&id);
        }
        r
    }
    pub fn io_process(&mut self, id: u32) {
        if !self.k.io.fds.get(&id).is_some_and(|f| f.done) {
            return;
        }
        if let Some(&th) = self.waiters(W::Io, id, false).first() {
            let d = self.thread(th).unwrap().wait.d;
            let r = self.io_collect(id);
            if d[1] != 0 {
                self.mem.w64(d[1], r);
            }
            self.wake(th, 0);
        }
    }

    pub fn list_dir(&mut self, path: &str) -> Option<Vec<DirEntry>> {
        let mut v = Vec::new();
        match self.locate(path) {
            Loc::Host(p) => {
                if !p.is_dir() {
                    return None;
                }
                let root = p == self.ms_root();
                if !root {
                    for n in [".", ".."] {
                        v.push(DirEntry { name: n.into(), dir: true, size: 0, lba: 0, time: 0 });
                    }
                }
                let mut l: Vec<_> = fs::read_dir(&p).ok()?.flatten().collect();
                l.sort_by_key(|e| e.file_name());
                for e in l {
                    let Ok(m) = e.metadata() else { continue };
                    let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
                    v.push(DirEntry { name: e.file_name().to_string_lossy().into_owned(), dir: m.is_dir(), size: if m.is_dir() { 0 } else { m.len() }, lba: 0, time: t });
                }
            }
            Loc::Disc(p) => {
                let d = self.k.disc.as_mut()?;
                let e = d.find(&p).filter(|e| e.dir)?;
                for n in [".", ".."] {
                    v.push(DirEntry { name: n.into(), dir: true, size: 0, lba: 0, time: 0 });
                }
                for x in d.list(&e) {
                    v.push(DirEntry { name: x.name, dir: x.dir, size: x.size as u64, lba: x.lba, time: 0 });
                }
            }
            _ => return None,
        }
        Some(v)
    }

    fn stat_of(&mut self, path: &str) -> Result<(DirEntry, bool), u32> {
        match self.locate(path) {
            Loc::Host(p) => {
                let m = fs::metadata(&p).map_err(|_| NOENT)?;
                let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
                Ok((DirEntry { name: String::new(), dir: m.is_dir(), size: if m.is_dir() { 0 } else { m.len() }, lba: 0, time: t }, true))
            }
            Loc::Disc(p) => {
                let e = self.k.disc.as_mut().and_then(|d| d.find(&p)).ok_or(NOENT)?;
                Ok((DirEntry { name: String::new(), dir: e.dir, size: e.size as u64, lba: e.lba, time: 0 }, false))
            }
            Loc::Sector(l, s) => Ok((DirEntry { name: String::new(), dir: false, size: s, lba: l, time: 0 }, false)),
            Loc::Raw => Ok((DirEntry { name: String::new(), dir: false, size: 0, lba: 0, time: 0 }, false)),
            Loc::NoDevice => Err(NODEV),
            _ => Err(NOENT),
        }
    }
    fn stat_bytes(&self, e: &DirEntry, ms: bool) -> Vec<u8> {
        let mode = if e.dir { 0x1000 | if ms { 0o777 } else { 0o555 } } else { 0x2000 | if ms { 0o777 } else { 0o555 } };
        let mut v: Vec<u8> = Vec::new();
        v.extend_from_slice(&(mode as u32).to_le_bytes());
        v.extend_from_slice(&(if e.dir { 0x10u32 } else { 0x20 }).to_le_bytes());
        v.extend_from_slice(&e.size.to_le_bytes());
        let t = super::misc::date_of(e.time as i64);
        for _ in 0..3 {
            v.extend_from_slice(&t);
        }
        v.extend_from_slice(&e.lba.to_le_bytes());
        v.extend_from_slice(&[0; 20]);
        v
    }
    /// Attente courte d'une opération synchrone ; la valeur rendue est déjà posée.
    fn io_delay(&mut self, us: u64) {
        if self.in_intr.is_some() || !self.dispatch || !self.intr_enabled {
            return self.eat_us(us);
        }
        let v = self.e.cpu.s.r[2];
        self.wait_us(W::Io, us, false);
        let th = self.cur;
        if let Some(t) = self.thread_mut(th) {
            t.wait.d[0] = v;
            t.wait.id = u32::MAX;
        }
    }
}

fn open(p: &mut Psp) {
    let (path, flags) = (p.a(0), p.a(1));
    let Some(path) = p.mem.cstr(path) else { return p.ret(0x8001_0016) };
    let r = p.io_open_kind(&path, flags);
    if p.k.io.trace {
        eprintln!("[io] ouverture {path} {flags:x} : {}", r.is_ok());
    }
    let v = match r {
        Ok(k) => p.new_fd(k, flags, &path),
        Err(e) => e,
    };
    p.ret(v);
    p.io_delay(1000);
}
fn open_async(p: &mut Psp) {
    let (path, flags) = (p.a(0), p.a(1));
    let Some(path) = p.mem.cstr(path) else { return p.ret(0x8001_0016) };
    if matches!(p.locate(&path), Loc::NoDevice) {
        return p.ret(NODEV);
    }
    if p.k.io.trace {
        eprintln!("[io] ouverture asynchrone {path}");
    }
    let id = p.new_fd(Kind::Pending(path.clone(), flags), flags, &path);
    p.ret(id);
    if (id as i32) > 0 {
        p.io_start(id, Op::Open(flags));
    }
}
fn check(p: &Psp, id: u32) -> Result<(), u32> {
    match p.k.io.fds.get(&id) {
        None => Err(BADF),
        Some(f) if f.op.is_some() => Err(ASYNC_BUSY),
        _ => Ok(()),
    }
}
fn read(p: &mut Psp) {
    let (id, a, n) = (p.a(0), p.a(1), p.a(2));
    if let Err(e) = check(p, id) {
        return p.ret(e);
    }
    if (n as i32) < 0 {
        return p.ret(0x8002_00D2);
    }
    if !p.mem.valid(a) && n > 0 {
        return p.ret(0x8002_00D3);
    }
    let r = p.io_read(id, a, n) as u32;
    if p.k.io.trace {
        eprintln!("[io] lecture {id} {n:x} -> {r:x} à {a:08x} ({})", p.k.io.fds[&id].path);
    }
    p.ret(r);
    p.io_delay(100 + r.min(n) as u64 / 20);
}
fn write(p: &mut Psp) {
    let (id, a, n) = (p.a(0), p.a(1), p.a(2));
    if id != 1 && id != 2 {
        if let Err(e) = check(p, id) {
            return p.ret(e);
        }
    }
    let r = p.io_write(id, a, n) as u32;
    p.ret(r);
    if id > 2 {
        p.io_delay(100 + n as u64 / 20);
    }
}
fn rw_async(p: &mut Psp, w: bool) {
    let (id, a, n) = (p.a(0), p.a(1), p.a(2));
    if let Err(e) = check(p, id) {
        return p.ret(e);
    }
    let fl = p.k.io.fds[&id].flags;
    if fl & (if w { 2 } else { 1 }) == 0 {
        return p.ret(BADF);
    }
    if p.k.io.trace {
        eprintln!("[io] lecture asynchrone {id} {n:x} à {a:08x} ({})", p.k.io.fds[&id].path);
    }
    p.ret(0);
    p.io_start(id, if w { Op::Write(a, n) } else { Op::Read(a, n) });
}
fn seek(p: &mut Psp, wide: bool) {
    let id = p.a(0);
    let (o, w) = if wide { (p.a64(2) as i64, p.a(4)) } else { (p.a(1) as i32 as i64, p.a(2)) };
    if let Err(e) = check(p, id) {
        return if wide { p.ret64(e as i32 as i64 as u64) } else { p.ret(e) };
    }
    let r = p.io_seek(id, o, w);
    if wide {
        p.ret64(r);
    } else {
        p.ret(r as u32);
    }
    p.eat_us(20);
}
fn seek_async(p: &mut Psp, wide: bool) {
    let id = p.a(0);
    let (o, w) = if wide { (p.a64(2) as i64, p.a(4)) } else { (p.a(1) as i32 as i64, p.a(2)) };
    if let Err(e) = check(p, id) {
        return p.ret(e);
    }
    p.ret(0);
    p.io_start(id, Op::Seek(o, w));
}
fn close(p: &mut Psp) {
    let id = p.a(0);
    match p.k.io.fds.remove(&id) {
        Some(_) => {
            p.ret(0);
            for th in p.waiters(W::Io, id, false) {
                p.wake(th, err::WAIT_DELETE);
            }
        }
        None => p.ret(BADF),
    }
}
fn close_async(p: &mut Psp) {
    let id = p.a(0);
    if let Err(e) = check(p, id) {
        return p.ret(e);
    }
    p.ret(0);
    p.io_start(id, Op::Close);
}
fn wait_async(p: &mut Psp, cb: bool) {
    let (id, out) = (p.a(0), p.a(1));
    let Some(f) = p.k.io.fds.get(&id) else { return p.ret(BADF) };
    if f.op.is_none() {
        return p.ret(NO_ASYNC);
    }
    if f.done {
        let r = p.io_collect(id);
        if out != 0 {
            p.mem.w64(out, r);
        }
        p.ret(0);
        if cb {
            super::thread::after_cb(p);
        }
        return;
    }
    if !p.can_wait() {
        return;
    }
    p.wait(W::Io, id, [0, out, 0, 0], 0, cb);
}
fn poll_async(p: &mut Psp) {
    let (id, out) = (p.a(0), p.a(1));
    let Some(f) = p.k.io.fds.get(&id) else { return p.ret(BADF) };
    if f.op.is_none() {
        return p.ret(NO_ASYNC);
    }
    if f.done {
        let r = p.io_collect(id);
        if out != 0 {
            p.mem.w64(out, r);
        }
        p.ret(0);
    } else {
        p.ret(1);
    }
}
fn stat_async(p: &mut Psp) {
    let (poll, out) = (p.a(1), p.a(2));
    p.e.cpu.s.r[5] = out;
    if poll != 0 {
        poll_async(p)
    } else {
        wait_async(p, false)
    }
}
fn async_cb(p: &mut Psp) {
    let (id, cb, arg) = (p.a(0), p.a(1), p.a(2));
    match p.k.io.fds.get_mut(&id) {
        Some(f) => {
            f.cb = (cb, arg);
            p.ret(0);
        }
        None => p.ret(BADF),
    }
}
fn async_prio(p: &mut Psp) {
    let (id, prio) = (p.a(0), p.a(1));
    if id != u32::MAX && !p.k.io.fds.contains_key(&id) {
        return p.ret(BADF);
    }
    if prio != u32::MAX && !(8..120).contains(&prio) {
        return p.ret(err::ILLEGAL_PRIORITY);
    }
    if let Some(f) = p.k.io.fds.get_mut(&id) {
        f.prio = prio;
    }
    p.ret(0);
}
fn cancel(p: &mut Psp) {
    let id = p.a(0);
    let v = if p.k.io.fds.contains_key(&id) { 0x8002_0324 } else { BADF };
    p.ret(v);
}

fn path_arg(p: &mut Psp) -> Option<String> {
    p.mem.cstr(p.a(0))
}
fn remove(p: &mut Psp) {
    let Some(path) = path_arg(p) else { return p.ret(NOENT) };
    let v = match p.locate(&path) {
        Loc::Host(f) if f.is_file() => {
            if fs::remove_file(f).is_ok() {
                0
            } else {
                0x8001_000D
            }
        }
        Loc::NoDevice => NODEV,
        Loc::Disc(_) => 0x8001_001E,
        _ => NOENT,
    };
    p.ret(v);
    p.io_delay(1000);
}
fn mkdir(p: &mut Psp) {
    let Some(path) = path_arg(p) else { return p.ret(NOENT) };
    let root = p.ms_root();
    let v = match p.locate(&path) {
        Loc::Host(f) => {
            if f.exists() {
                0x8001_0011
            } else {
                let _ = fs::create_dir_all(&root);
                if fs::create_dir(f).is_ok() {
                    0
                } else {
                    NOENT
                }
            }
        }
        Loc::NoDevice => NODEV,
        _ => NOENT,
    };
    p.ret(v);
    p.io_delay(1000);
}
fn rmdir(p: &mut Psp) {
    let Some(path) = path_arg(p) else { return p.ret(NOENT) };
    let v = match p.locate(&path) {
        Loc::Host(f) if f.is_dir() => {
            if fs::remove_dir(f).is_ok() {
                0
            } else {
                0x8001_005A
            }
        }
        Loc::NoDevice => NODEV,
        _ => NOENT,
    };
    p.ret(v);
    p.io_delay(1000);
}
fn rename(p: &mut Psp) {
    let (Some(a), Some(b)) = (p.mem.cstr(p.a(0)), p.mem.cstr(p.a(1))) else { return p.ret(NOENT) };
    let v = match p.locate(&a) {
        Loc::Host(f) if f.exists() => {
            // La destination est dans le même dossier.
            let name = b.rsplit(['/', ':']).next().unwrap_or(&b).to_string();
            let to = f.parent().map(|d| d.join(&name)).unwrap_or_default();
            if to.exists() && to != f {
                0x8001_0011
            } else if fs::rename(&f, &to).is_ok() {
                0
            } else {
                NOENT
            }
        }
        Loc::NoDevice => NODEV,
        _ => NOENT,
    };
    p.ret(v);
    p.io_delay(1000);
}
fn chdir(p: &mut Psp) {
    let Some(path) = path_arg(p) else { return p.ret(NOENT) };
    if path.contains(':') {
        p.k.cwd = path.trim_end_matches('/').to_string();
    } else if path == ".." {
        if let Some(i) = p.k.cwd.rfind('/') {
            p.k.cwd.truncate(i);
        }
    } else if path.starts_with('/') {
        let dev = p.k.cwd.split(':').next().unwrap_or("ms0").to_string();
        p.k.cwd = format!("{dev}:{}", path.trim_end_matches('/'));
    } else if path != "." && !path.is_empty() {
        p.k.cwd = format!("{}/{}", p.k.cwd, path.trim_end_matches('/'));
    }
    p.ret(0);
}
fn dopen(p: &mut Psp) {
    let Some(path) = path_arg(p) else { return p.ret(NOENT) };
    if matches!(p.locate(&path), Loc::NoDevice) {
        return p.ret(NODEV);
    }
    match p.list_dir(&path) {
        Some(l) => {
            let ms = matches!(p.locate(&path), Loc::Host(_));
            let mut id = 3;
            while p.k.io.fds.contains_key(&id) || p.k.io.dirs.contains_key(&id) {
                id += 1;
            }
            p.k.io.dirs.insert(id, (l, 0, ms));
            p.ret(id);
        }
        None => p.ret(NOENT),
    }
    p.io_delay(1000);
}
fn dread(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let Some((l, pos, ms)) = p.k.io.dirs.get_mut(&id) else { return p.ret(BADF) };
    if *pos >= l.len() {
        return p.ret(0);
    }
    let e = &l[*pos];
    *pos += 1;
    let e = DirEntry { name: e.name.clone(), dir: e.dir, size: e.size, lba: e.lba, time: e.time };
    let ms = *ms;
    let st = p.stat_bytes(&e, ms);
    p.mem.write(at, &st);
    p.mem.write_str(at + 88, &e.name, 256);
    if ms {
        // Nom court (DOS) et nom long dans la zone privée.
        let pv = p.mem.r32(at + 88 + 256);
        if p.mem.valid(pv) && p.mem.r32(pv) != 0 {
            let mut short = e.name.to_ascii_uppercase();
            short.truncate(12);
            p.mem.write_str(pv + 4, &short, 13);
            p.mem.write_str(pv + 20, &e.name, 1024);
        }
    }
    p.ret(1);
}
fn dclose(p: &mut Psp) {
    let id = p.a(0);
    let v = if p.k.io.dirs.remove(&id).is_some() { 0 } else { BADF };
    p.ret(v);
}
fn getstat(p: &mut Psp) {
    let Some(path) = path_arg(p) else { return p.ret(NOENT) };
    let at = p.a(1);
    let v = match p.stat_of(&path) {
        Ok((e, ms)) => {
            let b = p.stat_bytes(&e, ms);
            p.mem.write(at, &b);
            0
        }
        Err(e) => e,
    };
    p.ret(v);
    p.io_delay(500);
}

fn ioctl(p: &mut Psp) {
    let (id, cmd, _ia, _il, oa, ol) = (p.a(0), p.a(1), p.a(2), p.a(3), p.a(4), p.a(5));
    let Some(f) = p.k.io.fds.get_mut(&id) else { return p.ret(BADF) };
    match (cmd, &f.kind) {
        (0x0102_0004, Kind::Disc { lba, .. }) if ol >= 4 => {
            let v = *lba;
            p.mem.w32(oa, v);
            p.ret(0);
        }
        (0x0102_0007, Kind::Disc { size, .. }) if ol >= 8 => {
            let v = *size;
            p.mem.w64(oa, v);
            p.ret(0);
        }
        (0x0102_0006, _) if ol >= 4 => {
            let v = f.pos as u32;
            p.mem.w32(oa, v);
            p.ret(0);
        }
        (0x01F3_0003 | 0x01F1_00A6, _) => p.ret(0),
        _ => {
            p.warn(&format!("ioctl {cmd:08x}"));
            p.ret(0x8001_0086);
        }
    }
}
fn devctl(p: &mut Psp) {
    let dev = p.mem.cstr(p.a(0)).unwrap_or_default();
    let (cmd, ia, il, oa, ol) = (p.a(1), p.a(2), p.a(3), p.a(4), p.a(5));
    if dev == "emulator:" || dev == "kemulator:" {
        match cmd {
            1 => p.mem.w32(oa, 0),
            2 => {
                let d = p.mem.slice(ia, il).to_vec();
                p.output.extend_from_slice(&d);
            }
            0x20 => {
                let f = p.grab_frame();
                p.k.io.screenshots.push(f);
            }
            _ => {}
        }
        return p.ret(0);
    }
    if p.debug {
        eprintln!("devctl {dev} {cmd:08x} {ia:x} {il:x} {oa:x} {ol:x}");
    }
    let base = dev.trim_end_matches(':');
    match (base, cmd) {
        ("mscmhc0" | "ms0" | "memstick", 0x0202_5806) => {
            p.mem.w32(oa, 1);
            p.ret(0);
        }
        ("mscmhc0" | "memstick", 0x0202_5801) => {
            p.mem.w32(oa, if base == "memstick" { 4 } else { 1 });
            p.ret(0);
        }
        ("mscmhc0" | "fatms0" | "memstick", 0x0201_5804 | 0x0241_5821) => {
            let cb = p.mem.r32(ia);
            if p.callback(cb).is_none() {
                return p.ret(if base == "fatms0" { 0x8001_0016 } else { 0x8001_0016 });
            }
            p.k.ms_cb = cb;
            p.ret(0);
            p.notify_callback(cb, 1);
        }
        ("mscmhc0" | "fatms0" | "memstick", 0x0202_5805 | 0x0241_5822) => {
            p.k.ms_cb = 0;
            p.ret(0);
        }
        ("ms0" | "fatms0", 0x0242_5818) => {
            // Espace libre : pointeur vers cinq mots.
            let a = p.mem.r32(ia);
            let a = if p.mem.valid(a) { a } else { oa };
            for (i, v) in [0x1_0000u32 - 0x100, 0x8000, 0x8000, 0x200, 0x40].iter().enumerate() {
                p.mem.w32(a + 4 * i as u32, *v);
            }
            p.ret(0);
        }
        ("fatms0", 0x0242_5823) => {
            p.mem.w32(oa, 1);
            p.ret(0);
        }
        ("ms0" | "fatms0" | "mscmhc0", 0x0242_5824) => {
            p.mem.w32(oa, 0);
            p.ret(0);
        }
        ("umd0" | "umd1" | "umd" | "disc0", c) => {
            match c {
                0x01F2_0001 if ol >= 8 => {
                    p.mem.w32(oa, u32::MAX);
                    p.mem.w32(oa + 4, 0x10);
                }
                0x01F2_0002 | 0x01F2_0003 if ol >= 4 => {
                    let n = p.k.disc.as_ref().map(|d| d.size / 2048).unwrap_or(0) as u32;
                    p.mem.w32(oa, if c == 0x01F2_0002 { 0x10 } else { n });
                }
                _ => {}
            }
            p.ret(0);
        }
        _ => {
            p.warn(&format!("devctl {dev} {cmd:08x}"));
            p.ret(if ["ms0", "fatms0", "mscmhc0", "memstick"].contains(&base) { 0x8001_0016 } else { NODEV });
        }
    }
}
fn ok(p: &mut Psp) {
    p.ret(0);
}

pub const TABLE: &[(&str, F)] = &[
    ("sceIoOpen", open),
    ("sceIoOpenAsync", open_async),
    ("sceIoRead", read),
    ("sceIoReadAsync", |p| rw_async(p, false)),
    ("sceIoWrite", write),
    ("sceIoWriteAsync", |p| rw_async(p, true)),
    ("sceIoLseek", |p| seek(p, true)),
    ("sceIoLseek32", |p| seek(p, false)),
    ("sceIoLseekAsync", |p| seek_async(p, true)),
    ("sceIoLseek32Async", |p| seek_async(p, false)),
    ("sceIoClose", close),
    ("sceIoCloseAsync", close_async),
    ("sceIoWaitAsync", |p| wait_async(p, false)),
    ("sceIoWaitAsyncCB", |p| wait_async(p, true)),
    ("sceIoPollAsync", poll_async),
    ("sceIoGetAsyncStat", stat_async),
    ("sceIoSetAsyncCallback", async_cb),
    ("sceIoChangeAsyncPriority", async_prio),
    ("sceIoCancel", cancel),
    ("sceIoRemove", remove),
    ("sceIoMkdir", mkdir),
    ("sceIoRmdir", rmdir),
    ("sceIoRename", rename),
    ("sceIoChdir", chdir),
    ("sceIoDopen", dopen),
    ("sceIoDread", dread),
    ("sceIoDclose", dclose),
    ("sceIoGetstat", getstat),
    ("sceIoChstat", ok),
    ("sceIoIoctl", ioctl),
    ("sceIoDevctl", devctl),
    ("sceIoSync", ok),
    ("sceIoAssign", ok),
    ("sceIoUnassign", ok),
    ("sceIoGetDevType", |p| {
        let id = p.a(0);
        let v = match p.k.io.fds.get(&id).map(|f| &f.kind) {
            Some(Kind::Disc { .. }) => 0x20,
            Some(_) => 0x10,
            None => BADF,
        };
        p.ret(v)
    }),
    ("sceIoGetFdList", ok),
    ("sceKernelStdin", |p| p.ret(0)),
    ("sceKernelStdout", |p| p.ret(1)),
    ("sceKernelStderr", |p| p.ret(2)),
    ("sceKernelStdioRead", read),
    ("sceKernelStdioWrite", write),
    ("sceKernelStdioOpen", ok),
    ("sceKernelStdioClose", ok),
    ("sceKernelStdioLseek", ok),
    ("sceKernelStdioSendChar", ok),
];

#[allow(dead_code)]
fn unused() -> Rec {
    Rec::new(0)
}
