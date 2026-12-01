//! Fichiers : FS et FSA de coreinit (appels directs et différés), nn_save. Contenu en lecture seule ; sauvegardes et
//! carte SD dans le dossier du jeu.
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use super::fs::*;
use super::os::*;

const OK: i32 = 0;
const END: i32 = -2;
const EXISTS: i32 = -5;
const NOT_FOUND: i32 = -6;
const NOT_FILE: i32 = -7;
const NOT_DIR: i32 = -8;
const ACCESS: i32 = -9;
const PERMISSION: i32 = -10;
const FULL: i32 = -12;
const MEDIA: i32 = -17;
const FATAL: i32 = -0x400;

enum File {
    Host(std::fs::File),
    Part(std::fs::File, u64),
    Mem(Vec<u8>),
}
struct Open {
    f: File,
    pos: u64,
    len: u64,
    write: bool,
    append: bool,
}
/// Résultat différé d'une commande.
enum Done {
    Service(usize, u32, [u32; 4]),
    Message(u32, [u32; 4]),
}
type Listing = Vec<(String, bool, u64)>;
pub struct Fs {
    content: Content,
    dir: Option<PathBuf>,
    files: BTreeMap<u32, Open>,
    dirs: BTreeMap<u32, (Listing, usize)>,
    next: u32,
    cwd: String,
    pending: BTreeMap<u32, Done>,
    clients: u32,
}

/// Où mène un chemin.
enum Where {
    /// Chemin en minuscules dans le contenu.
    Content(String),
    Host(PathBuf),
    None,
}

impl Fs {
    pub fn new(content: Content, dir: Option<&Path>) -> Fs {
        Fs { content, dir: dir.map(Path::to_path_buf), files: BTreeMap::new(), dirs: BTreeMap::new(), next: 0, cwd: "/vol/content".into(), pending: BTreeMap::new(), clients: 0 }
    }
    /// Chemin absolu, sans « . » ni « .. ».
    fn norm(&self, p: &str) -> String {
        let p = p.strip_prefix("fs:").unwrap_or(p).replace('\\', "/");
        let full = if p.starts_with('/') { p } else if p.starts_with("vol/") { format!("/{p}") } else { format!("{}/{p}", self.cwd) };
        let mut v: Vec<&str> = Vec::new();
        for s in full.split('/') {
            match s {
                "" | "." => {}
                ".." => {
                    v.pop();
                }
                _ => v.push(s),
            }
        }
        format!("/{}", v.join("/"))
    }
    fn find(&self, p: &str) -> Where {
        let n = self.norm(p);
        let l = n.to_lowercase();
        for k in ["content", "code", "meta"] {
            if let Some(r) = l.strip_prefix(&format!("/vol/{k}")) {
                if r.is_empty() || r.starts_with('/') {
                    return Where::Content(format!("{k}{r}"));
                }
            }
        }
        let Some(d) = &self.dir else { return Where::None };
        for (pre, sub) in [("/vol/save", "sauvegardes"), ("/vol/external01", "sd"), ("/dev/sdcard01", "sd"), ("/vol/storage_mlc01", "mlc"), ("/vol/hfio01", "hfio")] {
            if let Some(r) = n.strip_prefix(pre) {
                if r.is_empty() || r.starts_with('/') {
                    let base = d.join(sub);
                    if matches!(sub, "sauvegardes" | "sd") {
                        let _ = std::fs::create_dir_all(&base);
                    }
                    return Where::Host(base.join(r.trim_start_matches('/').replace(':', "_")));
                }
            }
        }
        Where::None
    }
    /// Fichier entier (modules).
    pub fn read_all(&self, p: &str) -> Option<Vec<u8>> {
        match self.find(p) {
            Where::Content(k) => read_src(&self.content.files.get(&k)?.2),
            Where::Host(h) => std::fs::read(h).ok(),
            Where::None => None,
        }
    }
    pub fn program(&self) -> Option<Vec<u8>> {
        read_src(&self.content.files.get(&self.content.rpx)?.2)
    }
    pub fn title_id(&self) -> u64 {
        self.content.title_id
    }
    pub fn title(&self) -> &str {
        &self.content.title
    }
    /// (dossier, taille).
    fn stat(&self, p: &str) -> Result<(bool, u64), i32> {
        match self.find(p) {
            Where::Content(k) => {
                if let Some(f) = self.content.files.get(&k) {
                    return Ok((false, f.1));
                }
                let pre = format!("{k}/");
                if matches!(k.as_str(), "content" | "code" | "meta") || self.content.files.range(pre.clone()..).next().is_some_and(|f| f.0.starts_with(&pre)) {
                    return Ok((true, 0));
                }
                Err(NOT_FOUND)
            }
            Where::Host(h) => std::fs::metadata(h).map(|m| (m.is_dir(), m.len())).map_err(|_| NOT_FOUND),
            Where::None if matches!(self.norm(p).as_str(), "/" | "/vol" | "/dev") => Ok((true, 0)),
            Where::None => Err(NOT_FOUND),
        }
    }
    fn open(&mut self, p: &str, mode: &str) -> Result<u32, i32> {
        let (w, a, r) = (mode.starts_with('w'), mode.starts_with('a'), mode.starts_with('r'));
        if !w && !a && !r {
            return Err(FATAL);
        }
        let write = w || a || mode.contains('+');
        let o = match self.find(p) {
            Where::Content(k) => {
                if write {
                    return Err(PERMISSION);
                }
                let Some((_, n, s)) = self.content.files.get(&k) else { return Err(if self.stat(p).is_ok() { NOT_FILE } else { NOT_FOUND }) };
                let f = match s {
                    Src::Host(h) => File::Host(std::fs::File::open(h).map_err(|_| NOT_FOUND)?),
                    Src::Part(h, o, _) => File::Part(std::fs::File::open(&**h).map_err(|_| NOT_FOUND)?, *o),
                    s => File::Mem(read_src(s).ok_or(MEDIA)?),
                };
                Open { f, pos: 0, len: *n, write: false, append: false }
            }
            Where::Host(h) => {
                if h.is_dir() {
                    return Err(NOT_FILE);
                }
                let f = std::fs::OpenOptions::new().read(true).write(write).create(w || a).truncate(w).open(&h).map_err(|_| NOT_FOUND)?;
                let len = f.metadata().map_or(0, |m| m.len());
                Open { f: File::Host(f), pos: if a { len } else { 0 }, len, write, append: a }
            }
            Where::None => return Err(NOT_FOUND),
        };
        self.next += 1;
        self.files.insert(self.next, o);
        Ok(self.next)
    }
    fn read(&mut self, h: u32, b: &mut [u8]) -> Result<usize, i32> {
        let o = self.files.get_mut(&h).ok_or(FATAL)?;
        let n = (b.len() as u64).min(o.len.saturating_sub(o.pos)) as usize;
        let b = &mut b[..n];
        let ok = match &mut o.f {
            File::Host(f) => f.seek(SeekFrom::Start(o.pos)).is_ok() && f.read_exact(b).is_ok(),
            File::Part(f, s) => f.seek(SeekFrom::Start(*s + o.pos)).is_ok() && f.read_exact(b).is_ok(),
            File::Mem(m) => m.get(o.pos as usize..o.pos as usize + n).map(|s| b.copy_from_slice(s)).is_some(),
        };
        if !ok {
            return Err(MEDIA);
        }
        o.pos += n as u64;
        Ok(n)
    }
    fn write(&mut self, h: u32, b: &[u8]) -> Result<usize, i32> {
        let o = self.files.get_mut(&h).ok_or(FATAL)?;
        if o.append {
            o.pos = o.len;
        }
        let File::Host(f) = &mut o.f else { return Err(ACCESS) };
        if !o.write {
            return Err(ACCESS);
        }
        if f.seek(SeekFrom::Start(o.pos)).is_err() || f.write_all(b).is_err() {
            return Err(FULL);
        }
        o.pos += b.len() as u64;
        o.len = o.len.max(o.pos);
        Ok(b.len())
    }
    fn list(&self, p: &str) -> Result<Listing, i32> {
        if !self.stat(p)?.0 {
            return Err(NOT_DIR);
        }
        let mut v: Listing = Vec::new();
        match self.find(p) {
            Where::Content(k) => {
                let pre = format!("{k}/");
                for (_, f) in self.content.files.range(pre.clone()..).take_while(|x| x.0.starts_with(&pre)) {
                    let rest = &f.0[pre.len()..];
                    match rest.find('/') {
                        Some(i) if v.last().is_some_and(|x| x.0 == rest[..i]) => {}
                        Some(i) => v.push((rest[..i].to_string(), true, 0)),
                        None => v.push((rest.to_string(), false, f.1)),
                    }
                }
            }
            Where::Host(h) => {
                for e in std::fs::read_dir(h).map_err(|_| NOT_FOUND)?.flatten() {
                    let m = e.metadata();
                    v.push((e.file_name().to_string_lossy().into_owned(), m.as_ref().is_ok_and(|m| m.is_dir()), m.map_or(0, |m| m.len())));
                }
                v.sort();
            }
            Where::None => {}
        }
        Ok(v)
    }
}

// --- Commandes : `b` est l'indice du premier argument propre à la commande. ---

type Op = fn(&mut Os, usize) -> i32;

fn path(os: &Os, i: usize) -> String {
    os.mem.str(os.a(i))
}
fn put_stat(os: &Os, p: u32, dir: bool, n: u64) {
    os.mem.fill(p, 0, 0x64);
    os.mem.w32(p, if dir { 0x8000_0000 } else { 0x0100_0000 });
    os.mem.w32(p + 4, 0x666);
    os.mem.w32(p + 0x10, n as u32);
    os.mem.w32(p + 0x14, n as u32);
}
fn res(ok: bool, e: i32) -> i32 {
    if ok {
        OK
    } else {
        e
    }
}
fn op_ok(_: &mut Os, _: usize) -> i32 {
    OK
}
fn op_open(os: &mut Os, b: usize) -> i32 {
    open_to(os, b, b + 2)
}
fn op_open_ex(os: &mut Os, b: usize) -> i32 {
    open_to(os, b, b + 5)
}
fn open_to(os: &mut Os, b: usize, h: usize) -> i32 {
    let (p, m, out) = (path(os, b), path(os, b + 1), os.a(h));
    let r = os.fs.open(&p, &m);
    if os.trace || r.is_err() {
        os.warn(&format!("ouverture {p} ({m}) : {r:?}"));
    }
    match r {
        Ok(h) => {
            os.mem.w32(out, h);
            OK
        }
        Err(e) => e,
    }
}
fn op_close(os: &mut Os, b: usize) -> i32 {
    let h = os.a(b);
    res(os.fs.files.remove(&h).is_some(), FATAL)
}
fn transfer(os: &mut Os, p: u32, size: u32, count: u32, h: u32, write: bool) -> i32 {
    let n = size.saturating_mul(count).min(os.mem.room(p));
    let buf = os.mem.bytes(p, n);
    let r = if write { os.fs.write(h, buf) } else { os.fs.read(h, buf) };
    r.map_or_else(|e| e, |n| (n as u32 / size.max(1)) as i32)
}
fn op_read(os: &mut Os, b: usize) -> i32 {
    let (p, s, n, h) = (os.a(b), os.a(b + 1), os.a(b + 2), os.a(b + 3));
    transfer(os, p, s, n, h, false)
}
fn op_write(os: &mut Os, b: usize) -> i32 {
    let (p, s, n, h) = (os.a(b), os.a(b + 1), os.a(b + 2), os.a(b + 3));
    transfer(os, p, s, n, h, true)
}
fn at_pos(os: &mut Os, b: usize, write: bool) -> i32 {
    let (p, s, n, pos, h) = (os.a(b), os.a(b + 1), os.a(b + 2), os.a(b + 3), os.a(b + 4));
    match os.fs.files.get_mut(&h) {
        Some(f) => f.pos = pos as u64,
        None => return FATAL,
    }
    transfer(os, p, s, n, h, write)
}
fn op_read_pos(os: &mut Os, b: usize) -> i32 {
    at_pos(os, b, false)
}
fn op_write_pos(os: &mut Os, b: usize) -> i32 {
    at_pos(os, b, true)
}
fn op_set_pos(os: &mut Os, b: usize) -> i32 {
    let (h, p) = (os.a(b), os.a(b + 1));
    res(os.fs.files.get_mut(&h).map(|f| f.pos = p as u64).is_some(), FATAL)
}
fn op_get_pos(os: &mut Os, b: usize) -> i32 {
    let (h, p) = (os.a(b), os.a(b + 1));
    let v = os.fs.files.get(&h).map(|f| f.pos);
    if let Some(v) = v {
        os.mem.w32(p, v as u32);
    }
    res(v.is_some(), FATAL)
}
fn op_eof(os: &mut Os, b: usize) -> i32 {
    match os.fs.files.get(&os.a(b)) {
        Some(f) if f.pos >= f.len => END,
        Some(_) => OK,
        None => FATAL,
    }
}
fn op_truncate(os: &mut Os, b: usize) -> i32 {
    let h = os.a(b);
    match os.fs.files.get_mut(&h) {
        Some(o) if o.write => {
            if let File::Host(f) = &o.f {
                let _ = f.set_len(o.pos);
            }
            o.len = o.pos;
            OK
        }
        Some(_) => ACCESS,
        None => FATAL,
    }
}
fn op_stat_file(os: &mut Os, b: usize) -> i32 {
    let (h, p) = (os.a(b), os.a(b + 1));
    let n = os.fs.files.get(&h).map(|f| f.len);
    if let Some(n) = n {
        put_stat(os, p, false, n);
    }
    res(n.is_some(), FATAL)
}
fn op_stat(os: &mut Os, b: usize) -> i32 {
    let (p, out) = (path(os, b), os.a(b + 1));
    match os.fs.stat(&p) {
        Ok((d, n)) => {
            put_stat(os, out, d, n);
            OK
        }
        Err(e) => e,
    }
}
fn op_free(os: &mut Os, b: usize) -> i32 {
    os.mem.w64(os.a(b + 1), 1 << 30);
    OK
}
fn op_remove(os: &mut Os, b: usize) -> i32 {
    match os.fs.find(&path(os, b)) {
        Where::Host(h) if h.is_dir() => res(std::fs::remove_dir(h).is_ok(), EXISTS),
        Where::Host(h) => res(std::fs::remove_file(h).is_ok(), NOT_FOUND),
        Where::Content(_) => PERMISSION,
        Where::None => NOT_FOUND,
    }
}
fn op_rename(os: &mut Os, b: usize) -> i32 {
    match (os.fs.find(&path(os, b)), os.fs.find(&path(os, b + 1))) {
        (Where::Host(a), Where::Host(b)) => res(std::fs::rename(a, b).is_ok(), NOT_FOUND),
        _ => PERMISSION,
    }
}
fn op_mkdir(os: &mut Os, b: usize) -> i32 {
    match os.fs.find(&path(os, b)) {
        Where::Host(h) if h.exists() => EXISTS,
        Where::Host(h) => res(std::fs::create_dir(h).is_ok(), NOT_FOUND),
        Where::Content(_) => PERMISSION,
        Where::None => NOT_FOUND,
    }
}
fn op_open_dir(os: &mut Os, b: usize) -> i32 {
    let (p, out) = (path(os, b), os.a(b + 1));
    match os.fs.list(&p) {
        Ok(l) => {
            os.fs.next += 1;
            let h = os.fs.next;
            os.fs.dirs.insert(h, (l, 0));
            os.mem.w32(out, h);
            OK
        }
        Err(e) => e,
    }
}
fn op_read_dir(os: &mut Os, b: usize) -> i32 {
    let (h, p) = (os.a(b), os.a(b + 1));
    let Some(d) = os.fs.dirs.get_mut(&h) else { return FATAL };
    let Some(e) = d.0.get(d.1).cloned() else { return END };
    d.1 += 1;
    put_stat(os, p, e.1, e.2);
    os.mem.put_str(p + 0x64, &e.0, 256);
    OK
}
fn op_rewind(os: &mut Os, b: usize) -> i32 {
    let h = os.a(b);
    res(os.fs.dirs.get_mut(&h).map(|d| d.1 = 0).is_some(), FATAL)
}
fn op_close_dir(os: &mut Os, b: usize) -> i32 {
    let h = os.a(b);
    res(os.fs.dirs.remove(&h).is_some(), FATAL)
}
fn op_chdir(os: &mut Os, b: usize) -> i32 {
    let p = path(os, b);
    match os.fs.stat(&p) {
        Ok((true, _)) => {
            os.fs.cwd = os.fs.norm(&p);
            OK
        }
        Ok(_) => NOT_DIR,
        Err(e) => e,
    }
}
fn op_cwd(os: &mut Os, b: usize) -> i32 {
    let (p, n) = (os.a(b), os.a(b + 1));
    let c = format!("{}/", os.fs.cwd);
    os.mem.put_str(p, &c, n);
    OK
}
fn op_mount_source(os: &mut Os, b: usize) -> i32 {
    let (ty, p) = (os.a(b), os.a(b + 1));
    if ty != 0 || os.fs.dir.is_none() {
        return END;
    }
    os.mem.fill(p, 0, 0x300);
    os.mem.put_str(p, "/dev/sdcard01", 0x80);
    OK
}
fn op_mount(os: &mut Os, b: usize) -> i32 {
    os.mem.put_str(os.a(b + 1), "/vol/external01", os.a(b + 2));
    OK
}

// --- Appels ---

/// Fin d'une commande : 20 µs et 100 Mo/s.
fn cost(os: &Os, r: i32) -> u64 {
    os.now() + CLOCK / 50_000 + r.max(0) as u64 * (CLOCK / 100_000_000)
}
fn sync(os: &mut Os, op: Op) {
    let r = op(os, 2);
    os.ret(r as u32);
    let at = cost(os, r);
    os.block(Wait::Sleep, Some(at));
}
fn later(os: &mut Os, at: u64, d: Done) {
    os.fs.next += 1;
    let id = os.fs.next;
    os.fs.pending.insert(id, d);
    os.push_event(at, Event::Io(id));
}
pub fn done(os: &mut Os, id: u32) {
    match os.fs.pending.remove(&id) {
        Some(Done::Service(k, f, a)) => os.service(k, f, a),
        Some(Done::Message(q, m)) => {
            super::coreinit::send_message(os, q, m);
        }
        None => {}
    }
}
/// Commande différée : `a` indice de FSAsyncData.
fn run_async(os: &mut Os, op: Op, a: usize) {
    let (client, blk, data) = (os.a(0), os.a(1), os.a(a));
    let r = op(os, 2);
    finish_async(os, client, blk, data, r)
}
fn finish_async(os: &mut Os, client: u32, blk: u32, data: u32, r: i32) {
    let (cb, param, q) = (os.mem.r32(data), os.mem.r32(data + 4), os.mem.r32(data + 8));
    let res = ((blk + 0x3F) & !0x3F) + 0x96C;
    for (i, v) in [cb, param, q, res, 0, 0, 8, client, blk, r as u32].into_iter().enumerate() {
        os.mem.w32(res + 4 * i as u32, v);
    }
    let at = cost(os, r);
    if cb != 0 {
        let k = os.core;
        later(os, at, Done::Service(k, cb, [client, blk, r as u32, param]));
    } else if q != 0 {
        later(os, at, Done::Message(q, [res, 0, 0, 8]));
    }
    os.ret(0)
}
fn fsa(os: &mut Os, op: Op) {
    let r = op(os, 1);
    let v = match r {
        r if r >= 0 => r,
        END => -0x30004,
        EXISTS => -0x30016,
        NOT_FOUND => -0x30017,
        NOT_FILE => -0x30028,
        NOT_DIR => -0x30029,
        ACCESS => -0x30019,
        PERMISSION => -0x3001A,
        FULL => -0x3001C,
        _ => -0x30026,
    };
    os.ret(v as u32);
    let at = cost(os, r);
    os.block(Wait::Sleep, Some(at));
}
/// Sauvegardes : chemin relatif au dossier du compte, remplacé dans les arguments par le chemin complet.
fn save(os: &mut Os, op: Op, paths: usize, a: Option<usize>) {
    let slot = os.a(2) & 0xFF;
    let base = if slot == 255 { "/vol/save/common".to_string() } else { format!("/vol/save/{:08x}", 0x8000_0000u32 + slot.max(1)) };
    if let Where::Host(h) = os.fs.find(&base) {
        let _ = std::fs::create_dir_all(h);
    }
    let (client, blk, data) = (os.a(0), os.a(1), a.map(|a| os.a(a)));
    for i in 0..paths {
        let s = format!("{base}/{}", path(os, 3 + i));
        let p = os.io.save_path + 0x300 * i as u32;
        os.mem.put_str(p, &s, 0x300);
        os.c().s.r[6 + i] = p;
    }
    let r = op(os, 3);
    match data {
        Some(d) => finish_async(os, client, blk, d, r),
        None => os.ret(r as u32),
    }
}

macro_rules! fs {
    ($($n:literal, $a:literal, $op:ident, $k:literal;)*) => {
        &[$(("coreinit", $n, |os| sync(os, $op)), ("coreinit", $a, |os| run_async(os, $op, 2 + $k + 1)),)*]
    };
}
/// Commandes FS : nom, nom de la forme différée, routine, nombre d'arguments propres.
pub const FS: &[(&str, &str, Hle)] = fs! {
    "FSOpenFile", "FSOpenFileAsync", op_open, 3;
    "FSOpenFileEx", "FSOpenFileExAsync", op_open_ex, 6;
    "FSCloseFile", "FSCloseFileAsync", op_close, 1;
    "FSReadFile", "FSReadFileAsync", op_read, 5;
    "FSReadFileWithPos", "FSReadFileWithPosAsync", op_read_pos, 6;
    "FSWriteFile", "FSWriteFileAsync", op_write, 5;
    "FSWriteFileWithPos", "FSWriteFileWithPosAsync", op_write_pos, 6;
    "FSSetPosFile", "FSSetPosFileAsync", op_set_pos, 2;
    "FSGetPosFile", "FSGetPosFileAsync", op_get_pos, 2;
    "FSIsEof", "FSIsEofAsync", op_eof, 1;
    "FSTruncateFile", "FSTruncateFileAsync", op_truncate, 1;
    "FSFlushFile", "FSFlushFileAsync", op_ok, 1;
    "FSGetStatFile", "FSGetStatFileAsync", op_stat_file, 2;
    "FSGetStat", "FSGetStatAsync", op_stat, 2;
    "FSGetFreeSpaceSize", "FSGetFreeSpaceSizeAsync", op_free, 2;
    "FSRemove", "FSRemoveAsync", op_remove, 1;
    "FSRename", "FSRenameAsync", op_rename, 2;
    "FSMakeDir", "FSMakeDirAsync", op_mkdir, 1;
    "FSOpenDir", "FSOpenDirAsync", op_open_dir, 2;
    "FSReadDir", "FSReadDirAsync", op_read_dir, 2;
    "FSRewindDir", "FSRewindDirAsync", op_rewind, 1;
    "FSCloseDir", "FSCloseDirAsync", op_close_dir, 1;
    "FSChangeDir", "FSChangeDirAsync", op_chdir, 1;
    "FSGetCwd", "FSGetCwdAsync", op_cwd, 2;
    "FSChangeMode", "FSChangeModeAsync", op_ok, 3;
    "FSFlushQuota", "FSFlushQuotaAsync", op_ok, 1;
    "FSGetMountSource", "FSGetMountSourceAsync", op_mount_source, 2;
    "FSGetMountSourceNext", "FSGetMountSourceNextAsync", op_ok, 1;
    "FSMount", "FSMountAsync", op_mount, 3;
    "FSUnmount", "FSUnmountAsync", op_ok, 1;
    "FSBindMount", "FSBindMountAsync", op_ok, 2;
    "FSBindUnmount", "FSBindUnmountAsync", op_ok, 1;
};

const ZERO: Hle = |os| os.ret(0);
const NOP: Hle = |_| {};
const NONE: Hle = |os| os.ret(NOT_FOUND as u32);
const ADD: Hle = |os| {
    os.fs.clients += 1;
    os.ret(0)
};

pub const TABLE: &[(&str, &str, Hle)] = &[
    ("coreinit", "FSInit", NOP),
    ("coreinit", "FSShutdown", NOP),
    ("coreinit", "FSAddClient", ADD),
    ("coreinit", "FSAddClientEx", ADD),
    ("coreinit", "FSDelClient", |os| {
        os.fs.clients = os.fs.clients.saturating_sub(1);
        os.ret(0)
    }),
    ("coreinit", "FSGetClientNum", |os| {
        let n = os.fs.clients;
        os.ret(n)
    }),
    ("coreinit", "FSInitCmdBlock", |os| os.mem.fill(os.a(0), 0, 0xA80)),
    ("coreinit", "FSSetCmdPriority", ZERO),
    ("coreinit", "FSGetCmdPriority", |os| os.ret(16)),
    ("coreinit", "FSSetUserData", |os| os.mem.w32(((os.a(0) + 0x3F) & !0x3F) + 0x9F8, os.a(1))),
    ("coreinit", "FSGetUserData", |os| {
        let v = os.mem.r32(((os.a(0) + 0x3F) & !0x3F) + 0x9F8);
        os.ret(v)
    }),
    ("coreinit", "FSSetStateChangeNotification", NOP),
    ("coreinit", "FSGetVolumeState", |os| os.ret(1)),
    ("coreinit", "FSGetLastErrorCodeForViewer", ZERO),
    ("coreinit", "FSGetErrorCodeForViewer", ZERO),
    ("coreinit", "FSGetLastError", ZERO),
    ("coreinit", "FSGetEmulatedError", ZERO),
    ("coreinit", "FSCancelCommand", NOP),
    ("coreinit", "FSCancelAllCommands", NOP),
    ("coreinit", "FSGetAsyncResult", |os| {
        let v = os.mem.r32(os.a(0));
        os.ret(v)
    }),
    ("coreinit", "FSTimeToCalendarTime", |os| {
        let (t, p) = (os.a64(0), os.a(2));
        super::coreinit::to_calendar(os, t, p)
    }),
    ("coreinit", "FSAInit", ZERO),
    ("coreinit", "FSAShutdown", ZERO),
    ("coreinit", "FSAAddClient", |os| {
        os.fs.clients += 1;
        let n = os.fs.clients;
        os.ret(n)
    }),
    ("coreinit", "FSADelClient", ZERO),
    ("coreinit", "FSAOpenFile", |os| fsa(os, op_open)),
    ("coreinit", "FSAOpenFileEx", |os| fsa(os, op_open_ex)),
    ("coreinit", "FSACloseFile", |os| fsa(os, op_close)),
    ("coreinit", "FSAReadFile", |os| fsa(os, op_read)),
    ("coreinit", "FSAReadFileWithPos", |os| fsa(os, op_read_pos)),
    ("coreinit", "FSAWriteFile", |os| fsa(os, op_write)),
    ("coreinit", "FSAWriteFileWithPos", |os| fsa(os, op_write_pos)),
    ("coreinit", "FSASetPosFile", |os| fsa(os, op_set_pos)),
    ("coreinit", "FSAGetPosFile", |os| fsa(os, op_get_pos)),
    ("coreinit", "FSAIsEof", |os| fsa(os, op_eof)),
    ("coreinit", "FSATruncateFile", |os| fsa(os, op_truncate)),
    ("coreinit", "FSAFlushFile", |os| fsa(os, op_ok)),
    ("coreinit", "FSAGetStatFile", |os| fsa(os, op_stat_file)),
    ("coreinit", "FSAGetStat", |os| fsa(os, op_stat)),
    ("coreinit", "FSAGetFreeSpaceSize", |os| fsa(os, op_free)),
    ("coreinit", "FSARemove", |os| fsa(os, op_remove)),
    ("coreinit", "FSARename", |os| fsa(os, op_rename)),
    ("coreinit", "FSAMakeDir", |os| fsa(os, op_mkdir)),
    ("coreinit", "FSAOpenDir", |os| fsa(os, op_open_dir)),
    ("coreinit", "FSAReadDir", |os| fsa(os, op_read_dir)),
    ("coreinit", "FSARewindDir", |os| fsa(os, op_rewind)),
    ("coreinit", "FSACloseDir", |os| fsa(os, op_close_dir)),
    ("coreinit", "FSAChangeDir", |os| fsa(os, op_chdir)),
    ("coreinit", "FSAGetCwd", |os| fsa(os, op_cwd)),
    ("coreinit", "FSAChangeMode", |os| fsa(os, op_ok)),
    ("coreinit", "FSAFlushVolume", |os| fsa(os, op_ok)),
    ("coreinit", "FSAFlushQuota", |os| fsa(os, op_ok)),
    ("coreinit", "FSAMount", |os| fsa(os, op_ok)),
    ("coreinit", "FSAUnmount", |os| fsa(os, op_ok)),
    ("coreinit", "FSAGetDeviceInfo", |os| {
        let p = os.a(2);
        os.mem.fill(p, 0, 0x28);
        os.mem.w64(p + 8, 1 << 21);
        os.mem.w32(p + 0x10, 512);
        os.ret(0)
    }),
    // Sauvegardes
    ("nn_save", "SAVEInit", ZERO),
    ("nn_save", "SAVEShutdown", NOP),
    ("nn_save", "SAVEInitSaveDir", ZERO),
    ("nn_save", "SAVEOpenFile", |os| save(os, op_open, 1, None)),
    ("nn_save", "SAVEOpenFileAsync", |os| save(os, op_open, 1, Some(7))),
    ("nn_save", "SAVEGetStat", |os| save(os, op_stat, 1, None)),
    ("nn_save", "SAVEGetStatAsync", |os| save(os, op_stat, 1, Some(6))),
    ("nn_save", "SAVERemove", |os| save(os, op_remove, 1, None)),
    ("nn_save", "SAVERemoveAsync", |os| save(os, op_remove, 1, Some(5))),
    ("nn_save", "SAVERename", |os| save(os, op_rename, 2, None)),
    ("nn_save", "SAVERenameAsync", |os| save(os, op_rename, 2, Some(6))),
    ("nn_save", "SAVEMakeDir", |os| save(os, op_mkdir, 1, None)),
    ("nn_save", "SAVEMakeDirAsync", |os| save(os, op_mkdir, 1, Some(5))),
    ("nn_save", "SAVEOpenDir", |os| save(os, op_open_dir, 1, None)),
    ("nn_save", "SAVEOpenDirAsync", |os| save(os, op_open_dir, 1, Some(6))),
    ("nn_save", "SAVEGetFreeSpaceSize", |os| {
        os.mem.w64(os.a(3), 1 << 28);
        os.ret(0)
    }),
    ("nn_save", "SAVEFlushQuota", ZERO),
    ("nn_save", "SAVEFlushQuotaAsync", |os| {
        let (c, b, d) = (os.a(0), os.a(1), os.a(4));
        finish_async(os, c, b, d, OK)
    }),
    ("nn_save", "SAVEGetSharedDataTitlePath", NONE),
    ("nn_save", "SAVEGetSharedSaveDataPath", NONE),
    ("nn_save", "SAVEGetNoDeleteSaveDataPath", NONE),
];
