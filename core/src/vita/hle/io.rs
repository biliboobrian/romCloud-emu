//! Fichiers et dossiers.
use super::{misc, F};
use crate::vita::fs::{self, Data};
use crate::vita::Vita;

fn stat_out(v: &Vita, p: u32, s: &fs::Stat) {
    let m = v.mem;
    m.slice_mut(p, 88).fill(0);
    // Droits et genre ; taille ; dates fixes (reproductibles).
    m.w32(p, if s.dir { 0o010_777 } else { 0o020_666 });
    m.w32(p + 4, if s.dir { 0x10 } else { 0x20 });
    m.w64(p + 8, s.size);
    for k in 0..3 {
        misc::put_date(v, p + 16 + 16 * k, 1_577_836_800_000_000);
    }
}

fn open(v: &mut Vita) -> u32 {
    let (path, flags) = (v.mem.cstr(v.a(0)), v.a(1));
    match v.fs.open(&path, flags) {
        Ok(h) => {
            let id = v.uid();
            v.fs.handles.insert(id, h);
            id
        }
        Err(e) => {
            if v.trace {
                eprintln!("[vita] ouverture de {path} : {e:x}");
            }
            e
        }
    }
}
fn close(v: &mut Vita) -> u32 {
    let id = v.a(0);
    if v.fs.handles.remove(&id).is_some() { 0 } else { fs::EBADF }
}
fn read_to(v: &mut Vita, id: u32, p: u32, n: u32, at: Option<u64>) -> u32 {
    let m = v.mem;
    let Some(h) = v.fs.handles.get_mut(&id) else { return if id == 0 { 0 } else { fs::EBADF } };
    if h.flags & 1 == 0 {
        return fs::EBADF;
    }
    let b = m.slice_mut(p, n);
    if b.is_empty() && n != 0 {
        return super::err::ILLEGAL_ADDR;
    }
    let pos = at.unwrap_or(h.pos);
    let k = h.read_at(pos, b);
    if at.is_none() {
        h.pos += k as u64;
    }
    k as u32
}
fn write_from(v: &mut Vita, id: u32, p: u32, n: u32, at: Option<u64>) -> u32 {
    let m = v.mem;
    // Image tenue sur le processeur graphique (capture d'écran) : ramenée en mémoire avant d'être lue.
    if let Some(g) = v.gxm.gpu.as_mut() {
        g.need(p, n);
    }
    if id == 1 || id == 2 {
        v.print(m.slice(p, n));
        return n;
    }
    let Some(h) = v.fs.handles.get_mut(&id) else { return fs::EBADF };
    if matches!(h.data, Data::Tty) {
        v.print(m.slice(p, n));
        return n;
    }
    if h.flags & 2 == 0 {
        return fs::EBADF;
    }
    let pos = match at {
        Some(p) => p,
        None if h.flags & 0x100 != 0 => h.len(),
        None => h.pos,
    };
    match h.write_at(pos, m.slice(p, n)) {
        Ok(k) => {
            if at.is_none() {
                h.pos = pos + k as u64;
            }
            k as u32
        }
        Err(e) => e,
    }
}
fn read(v: &mut Vita) -> u32 {
    let (id, p, n) = (v.a(0), v.a(1), v.a(2));
    read_to(v, id, p, n, None)
}
fn write(v: &mut Vita) -> u32 {
    let (id, p, n) = (v.a(0), v.a(1), v.a(2));
    write_from(v, id, p, n, None)
}
/// (descripteur, tampon, taille, décalage de 64 bits aligné : sur la pile).
fn pread(v: &mut Vita) -> u32 {
    let (id, p, n, o) = (v.a(0), v.a(1), v.a(2), v.a64(4));
    read_to(v, id, p, n, Some(o))
}
fn pwrite(v: &mut Vita) -> u32 {
    let (id, p, n, o) = (v.a(0), v.a(1), v.a(2), v.a64(4));
    write_from(v, id, p, n, Some(o))
}
fn seek_to(v: &mut Vita, id: u32, off: i64, whence: u32) -> i64 {
    let Some(h) = v.fs.handles.get_mut(&id) else { return fs::EBADF as i32 as i64 };
    let base = match whence {
        0 => 0,
        1 => h.pos as i64,
        2 => h.len() as i64,
        _ => return fs::EINVAL as i32 as i64,
    };
    let p = base.saturating_add(off);
    if p < 0 {
        return fs::EINVAL as i32 as i64;
    }
    h.pos = p as u64;
    p
}
fn lseek(v: &mut Vita) -> u32 {
    // Décalage en r2:r3, origine sur la pile.
    let (id, off, w) = (v.a(0), v.a64(2) as i64, v.a(4));
    let r = seek_to(v, id, off, w);
    v.ret64(r as u64)
}
fn lseek32(v: &mut Vita) -> u32 {
    let (id, off, w) = (v.a(0), v.a(1) as i32 as i64, v.a(2));
    seek_to(v, id, off, w) as u32
}
fn unit(r: Result<(), u32>) -> u32 {
    r.err().unwrap_or(0)
}
fn mkdir(v: &mut Vita) -> u32 {
    let p = v.mem.cstr(v.a(0));
    unit(v.fs.mkdir(&p))
}
fn rmdir(v: &mut Vita) -> u32 {
    let p = v.mem.cstr(v.a(0));
    unit(v.fs.remove(&p, true))
}
fn remove(v: &mut Vita) -> u32 {
    let p = v.mem.cstr(v.a(0));
    unit(v.fs.remove(&p, false))
}
fn rename(v: &mut Vita) -> u32 {
    let (a, b) = (v.mem.cstr(v.a(0)), v.mem.cstr(v.a(1)));
    unit(v.fs.rename(&a, &b))
}
fn getstat(v: &mut Vita) -> u32 {
    let (path, p) = (v.mem.cstr(v.a(0)), v.a(1));
    match v.fs.stat(&path) {
        Ok(s) => {
            stat_out(v, p, &s);
            0
        }
        Err(e) => e,
    }
}
fn getstat_fd(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    if v.fs.dirs.contains_key(&id) {
        stat_out(v, p, &fs::Stat { name: String::new(), dir: true, size: 0 });
        return 0;
    }
    let Some(h) = v.fs.handles.get(&id) else { return fs::EBADF };
    let s = fs::Stat { name: String::new(), dir: false, size: h.len() };
    stat_out(v, p, &s);
    0
}
fn dopen(v: &mut Vita) -> u32 {
    let path = v.mem.cstr(v.a(0));
    match v.fs.list(&path) {
        Ok(list) => {
            let id = v.uid();
            v.fs.dirs.insert(id, fs::Dir { list, pos: 0 });
            id
        }
        Err(e) => e,
    }
}
fn dread(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    let Some(d) = v.fs.dirs.get_mut(&id) else { return fs::EBADF };
    let Some(s) = d.list.get(d.pos).cloned() else { return 0 };
    d.pos += 1;
    stat_out(v, p, &s);
    let n = s.name.as_bytes();
    let n = &n[..n.len().min(255)];
    v.mem.slice_mut(p + 88, 264).fill(0);
    v.mem.slice_mut(p + 88, n.len() as u32).copy_from_slice(n);
    1
}
fn dclose(v: &mut Vita) -> u32 {
    let id = v.a(0);
    if v.fs.dirs.remove(&id).is_some() { 0 } else { fs::EBADF }
}
fn zero(_: &mut Vita) -> u32 {
    0
}
fn devctl(v: &mut Vita) -> u32 {
    let (cmd, out, n) = (v.a(1), v.a(4), v.a(5));
    if cmd == 0x3001 && n >= 20 {
        // Place libre.
        v.mem.w64(out, 8 << 30);
        v.mem.w64(out + 8, 4 << 30);
        v.mem.w32(out + 16, 0x8000);
        return 0;
    }
    fs::EINVAL
}
fn chstat_fd(v: &mut Vita) -> u32 {
    let (id, p, bits) = (v.a(0), v.a(1), v.a(2));
    let size = v.mem.r64(p + 8);
    let Some(h) = v.fs.handles.get_mut(&id) else { return fs::EBADF };
    if bits & 4 != 0 {
        if let Data::File(f) = &h.data {
            return if f.set_len(size.min(1 << 32)).is_ok() { 0 } else { fs::EIO };
        }
    }
    0
}

pub const TABLE: &[(&str, F)] = &[
    ("sceIoOpen", open),
    ("_sceIoOpen", open),
    ("sceIoClose", close),
    ("sceIoRead", read),
    ("sceIoWrite", write),
    ("sceIoPread", pread),
    ("sceIoPwrite", pwrite),
    ("sceIoLseek", lseek),
    ("sceIoLseek32", lseek32),
    ("sceIoMkdir", mkdir),
    ("_sceIoMkdir", mkdir),
    ("sceIoRmdir", rmdir),
    ("_sceIoRmdir", rmdir),
    ("sceIoRemove", remove),
    ("_sceIoRemove", remove),
    ("sceIoRename", rename),
    ("_sceIoRename", rename),
    ("sceIoGetstat", getstat),
    ("_sceIoGetstat", getstat),
    ("sceIoGetstatByFd", getstat_fd),
    ("_sceIoGetstatByFd", getstat_fd),
    ("sceIoDopen", dopen),
    ("_sceIoDopen", dopen),
    ("sceIoDread", dread),
    ("_sceIoDread", dread),
    ("sceIoDclose", dclose),
    ("sceIoSync", zero),
    ("_sceIoSync", zero),
    ("sceIoSyncByFd", zero),
    ("sceIoDevctl", devctl),
    ("sceIoChstat", zero),
    ("sceIoChstatByFd", chstat_fd),
    ("_sceIoChstatByFd", chstat_fd),
    ("sceIoSetPriority", zero),
    ("sceIoSetProcessDefaultPriority", zero),
    ("sceIoSetThreadDefaultPriority", zero),
    ("sceIoGetPriority", zero),
];
