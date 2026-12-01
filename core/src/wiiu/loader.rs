//! Chargeur des modules RPX/RPL (ELF de Cafe : sections compressées, relocations, imports par nom, stockage par fil) et
//! des ELF simples du Homebrew Launcher ; OSDynLoad.
use std::collections::HashMap;

use super::mem::*;
use super::os::*;

const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_EXPORTS: u32 = 0x8000_0001;
const SHT_IMPORTS: u32 = 0x8000_0002;
const SHT_CRCS: u32 = 0x8000_0003;
const SHT_FILEINFO: u32 = 0x8000_0004;
const SHF_WRITE: u32 = 1;
const SHF_ALLOC: u32 = 2;
const SHF_EXEC: u32 = 4;
const SHF_TLS: u32 = 0x400;
const SHF_ZLIB: u32 = 0x0800_0000;

#[derive(Clone, Default)]
pub struct Section {
    pub name: String,
    pub ty: u32,
    pub flags: u32,
    pub addr: u32,
    pub data: Vec<u8>,
    pub size: u32,
    pub link: u32,
    pub info: u32,
    pub align: u32,
    /// Adresse de chargement.
    pub at: u32,
}

#[derive(Default)]
pub struct Module {
    pub name: String,
    pub handle: u32,
    pub entry: u32,
    pub sda: (u32, u32),
    pub stack: u32,
    pub text: (u32, u32),
    pub data: (u32, u32),
    pub exports: HashMap<String, u32>,
    pub data_exports: HashMap<String, u32>,
    pub tls_index: u32,
    pub tls_image: Vec<u8>,
    pub tls_size: u32,
    pub tls_align: u32,
    /// Bibliothèque simulée : pas de code.
    pub hle: bool,
    pub refs: u32,
    pub elf: bool,
}

#[derive(Default)]
pub struct Loader {
    pub modules: Vec<Module>,
    pub code_next: u32,
    pub data_next: u32,
    next_handle: u32,
    alloc: (u32, u32),
    tls_alloc: (u32, u32),
    vars: HashMap<String, u32>,
}

impl Loader {
    /// Variable exportée déjà importée par le programme.
    pub fn var(&self, lib: &str, name: &str) -> Option<u32> {
        self.vars.get(&format!("{lib}.{name}")).copied()
    }
}

fn be16(d: &[u8], o: usize) -> u32 {
    d.get(o..o + 2).map_or(0, |b| u16::from_be_bytes([b[0], b[1]]) as u32)
}
fn be32(d: &[u8], o: usize) -> u32 {
    d.get(o..o + 4).map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}
fn cstr(d: &[u8], o: usize) -> String {
    let s = d.get(o..).unwrap_or(&[]);
    String::from_utf8_lossy(&s[..s.iter().position(|&c| c == 0).unwrap_or(s.len())]).into_owned()
}

pub fn is_rpl(d: &[u8]) -> bool {
    d.len() > 0x34 && &d[..4] == b"\x7fELF" && be16(d, 7) == 0xCAFE
}
pub fn is_elf(d: &[u8]) -> bool {
    d.len() > 0x34 && &d[..4] == b"\x7fELF" && d[4] == 1 && d[5] == 2 && be16(d, 0x12) == 20
}

/// Sections décompressées.
pub fn sections(d: &[u8]) -> Result<Vec<Section>, String> {
    let (off, n, strx) = (be32(d, 0x20) as usize, be16(d, 0x30) as usize, be16(d, 0x32) as usize);
    let mut v = Vec::new();
    for i in 0..n {
        let h = off + 40 * i;
        let f = |k: usize| be32(d, h + 4 * k);
        let (ty, flags, o, size) = (f(1), f(2), f(4) as usize, f(5) as usize);
        let mut data = Vec::new();
        let mut len = size as u32;
        if ty != SHT_NOBITS && o != 0 && size != 0 {
            let raw = d.get(o..o + size).ok_or("RPX tronqué")?;
            if flags & SHF_ZLIB != 0 {
                len = be32(raw, 0);
                if len > 0x1000_0000 {
                    return Err("RPX : section trop grande".into());
                }
                data = crate::arcade::romset::inflate(raw.get(6..).unwrap_or(&[]), len as usize).ok_or("RPX : section compressée illisible")?;
            } else {
                data = raw.to_vec();
            }
        }
        v.push(Section { name: String::new(), ty, flags, addr: f(3), data, size: len, link: f(6), info: f(7), align: f(8).max(1), at: 0 });
        if i == strx && false {
            break;
        }
        let nm = f(0);
        v[i].name = format!("\u{1}{nm}");
    }
    let names = v.get(strx).map(|s| s.data.clone()).unwrap_or_default();
    for s in &mut v {
        let o: usize = s.name[1..].parse().unwrap_or(0);
        s.name = cstr(&names, o);
    }
    Ok(v)
}

/// Nom de bibliothèque d'après une section d'import (« .fimport_gx2 » ou nom nu).
fn lib_name(s: &str) -> String {
    let s = s.strip_prefix(".fimport_").or(s.strip_prefix(".dimport_")).unwrap_or(s);
    let s = s.to_ascii_lowercase();
    s.strip_suffix(".rpl").unwrap_or(&s).to_string()
}

impl Os {
    /// Charge un module ; rend son indice.
    pub fn load_module(&mut self, name: &str, d: &[u8]) -> Result<usize, String> {
        if !is_elf(d) {
            return Err(format!("{name} : pas un exécutable PowerPC"));
        }
        if !is_rpl(d) {
            return self.load_elf(name, d);
        }
        let mut s = sections(d)?;
        let fi = s.iter().find(|x| x.ty == SHT_FILEINFO).map(|x| x.data.clone()).unwrap_or_default();
        if fi.len() < 0x60 {
            return Err(format!("{name} : informations de module absentes"));
        }
        let first = self.ld.modules.iter().all(|m| m.hle);
        if self.ld.code_next == 0 {
            self.ld.code_next = CODE;
            self.ld.data_next = MEM2;
        }
        // Bornes des sections de chaque sorte.
        let kind = |x: &Section| {
            if x.flags & SHF_ALLOC == 0 || x.ty == 0 || x.ty == SHT_CRCS || x.ty == SHT_FILEINFO {
                3
            } else if x.flags & SHF_EXEC != 0 && x.ty != SHT_EXPORTS && x.ty != SHT_IMPORTS && x.addr < 0x1000_0000 {
                0
            } else if x.addr >= 0xC000_0000 || x.ty == SHT_EXPORTS || x.ty == SHT_IMPORTS {
                2
            } else {
                1
            }
        };
        let mut lo = [u32::MAX; 4];
        let mut hi = [0u32; 4];
        for x in &s {
            let k = kind(x);
            lo[k] = lo[k].min(x.addr);
            hi[k] = hi[k].max(x.addr.wrapping_add(x.size));
        }
        let mut delta = [0u32; 4];
        let align = |a: u32, n: u32| (a + n - 1) & !(n - 1);
        for k in 0..2 {
            if hi[k] == 0 {
                continue;
            }
            let next = if k == 0 { self.ld.code_next } else { self.ld.data_next };
            let a = if first && lo[k] >= next { lo[k] } else { align(next, 0x1000) + (lo[k] & 0xFFF) };
            delta[k] = a.wrapping_sub(lo[k]);
            let end = align(hi[k].wrapping_add(delta[k]), 0x1000);
            // Place pour les relais des appels lointains.
            if k == 0 {
                self.ld.code_next = end + 0x1_0000;
                if self.ld.code_next > CODE + CODE_LEN {
                    return Err("code trop grand".into());
                }
            } else {
                self.ld.data_next = end;
                if end > MEM2 + MEM2_LEN {
                    return Err("données trop grandes".into());
                }
            }
        }
        for x in s.iter_mut() {
            let k = kind(x);
            if k < 2 {
                x.at = x.addr.wrapping_add(delta[k]);
                if x.ty == SHT_NOBITS {
                    self.mem.fill(x.at, 0, x.size);
                } else {
                    self.mem.put(x.at, &x.data);
                }
            } else {
                x.at = x.addr;
            }
        }
        let mut m = Module { name: name.to_string(), refs: 1, ..Default::default() };
        let map = |a: u32| if a == 0 { 0 } else if a < 0x1000_0000 { a.wrapping_add(delta[0]) } else { a.wrapping_add(delta[1]) };
        m.entry = map(be32(d, 0x18));
        m.sda = (map(be32(&fi, 0x24)), map(be32(&fi, 0x28)));
        m.stack = be32(&fi, 0x2C);
        m.tls_index = be16(&fi, 0x58);
        m.tls_align = 1 << be16(&fi, 0x5A).min(16);
        m.text = (map(lo[0]), hi[0].wrapping_sub(lo[0]));
        m.data = (map(lo[1]), hi[1].wrapping_sub(lo[1]));
        // Stockage par fil : image de départ.
        let tls: Vec<&Section> = s.iter().filter(|x| x.flags & SHF_TLS != 0 && x.flags & SHF_ALLOC != 0).collect();
        let tls_lo = tls.iter().map(|x| x.addr).min().unwrap_or(0);
        for x in &tls {
            let o = (x.addr - tls_lo) as usize;
            let end = o + x.size as usize;
            if m.tls_image.len() < end {
                m.tls_image.resize(end, 0);
            }
            if x.ty != SHT_NOBITS {
                m.tls_image[o..o + x.data.len()].copy_from_slice(&x.data);
            }
        }
        m.tls_size = m.tls_image.len() as u32;
        for x in s.iter().filter(|x| x.ty == SHT_EXPORTS) {
            let n = be32(&x.data, 0) as usize;
            for i in 0..n {
                let (v, o) = (be32(&x.data, 8 + 8 * i), be32(&x.data, 12 + 8 * i));
                let nm = cstr(&x.data, (o & 0x7FFF_FFFF) as usize);
                if x.flags & SHF_EXEC != 0 {
                    m.exports.insert(nm, map(v));
                } else {
                    m.data_exports.insert(nm, map(v));
                }
            }
        }
        self.ld.next_handle += 1;
        m.handle = 0x1000 + self.ld.next_handle;
        let index = self.ld.modules.len();
        self.ld.modules.push(m);

        // Imports et symboles.
        let mut tramp: HashMap<(u32, bool), u32> = HashMap::new();
        let end_text = align(hi[0].wrapping_add(delta[0]), 0x1000);
        let mut tramp_next = end_text;
        for ri in 0..s.len() {
            if s[ri].ty != SHT_RELA {
                continue;
            }
            let (target, sym) = (s[ri].info as usize, s[ri].link as usize);
            if target >= s.len() || sym >= s.len() || kind(&s[target]) > 1 {
                continue;
            }
            let strs = s[sym].link as usize;
            let mut cache: HashMap<u32, (u32, bool)> = HashMap::new();
            let rel = std::mem::take(&mut s[ri].data);
            for e in rel.chunks_exact(12) {
                let (off, info, add) = (be32(e, 0), be32(e, 4), be32(e, 8));
                let (ty, si) = (info & 255, info >> 8);
                if ty == 0 {
                    continue;
                }
                let at = off.wrapping_add(delta[kind(&s[target])]);
                let (sv, import) = match cache.get(&si) {
                    Some(&v) => v,
                    None => {
                        let o = 16 * si as usize;
                        let y = &s[sym].data;
                        let (nm, val, inf, shn) = (be32(y, o), be32(y, o + 4), y.get(o + 12).copied().unwrap_or(0), be16(y, o + 14) as usize);
                        let v = if shn < s.len() && s[shn].ty == SHT_IMPORTS {
                            let lib = lib_name(&s[shn].name);
                            let name = cstr(&s[strs].data, nm as usize);
                            let data = inf & 15 == 1 || s[shn].flags & SHF_EXEC == 0;
                            if inf & 15 == 3 {
                                (0, true)
                            } else {
                                (self.import(&lib, &name, data)?, true)
                            }
                        } else if shn < s.len() && shn > 0 {
                            (val.wrapping_add(delta[kind(&s[shn])] & if kind(&s[shn]) < 2 { !0 } else { 0 }), false)
                        } else {
                            (val, false)
                        };
                        cache.insert(si, v);
                        v
                    }
                };
                let v = sv.wrapping_add(add);
                match ty {
                    1 => self.mem.w32(at, v),
                    4 => self.mem.w16(at, v as u16),
                    5 => self.mem.w16(at, (v >> 16) as u16),
                    6 => self.mem.w16(at, (v.wrapping_add(0x8000) >> 16) as u16),
                    10 | 11 => {
                        let d = v.wrapping_sub(at) as i32;
                        let lim = if ty == 10 { 1 << 25 } else { 1 << 15 };
                        let mut d = d;
                        if d >= lim || d < -lim {
                            // Relais à la fin du code (ou juste avant, s'il est plus près).
                            let key = (v, false);
                            let a = match tramp.get(&key) {
                                Some(&a) => a,
                                None => {
                                    let a = tramp_next;
                                    tramp_next += 16;
                                    if tramp_next > end_text + 0x1_0000 {
                                        return Err("trop d'appels lointains".into());
                                    }
                                    let w = self.mem.r32(v);
                                    let ws = if w >> 26 == 1 { [w, 0x4E80_0020, 0, 0] } else { [0x3D60_0000 | v >> 16, 0x616B_0000 | v & 0xFFFF, 0x7D69_03A6, 0x4E80_0420] };
                                    for (i, w) in ws.into_iter().enumerate() {
                                        self.mem.w32(a + 4 * i as u32, w);
                                    }
                                    tramp.insert(key, a);
                                    a
                                }
                            };
                            d = a.wrapping_sub(at) as i32;
                            if d >= lim || d < -lim {
                                return Err(format!("{name} : appel hors de portée en {at:08x}"));
                            }
                        }
                        let m = if ty == 10 { 0x03FF_FFFC } else { 0xFFFC };
                        let w = self.mem.r32(at);
                        self.mem.w32(at, w & !m | d as u32 & m);
                    }
                    26 => self.mem.w32(at, v.wrapping_sub(at)),
                    // Stockage par fil.
                    68 => {
                        let i = self.ld.modules[index].tls_index;
                        self.mem.w32(at, i)
                    }
                    78 => self.mem.w32(at, v.wrapping_sub(tls_lo)),
                    // Petites zones de données (r13, r2, 0).
                    109 | 180..=182 => {
                        let (sda, sda2) = self.ld.modules[index].sda;
                        let (r, b) = if v.wrapping_sub(sda.wrapping_sub(0x8000)) < 0x1_0000 { (13, sda) } else if v.wrapping_sub(sda2.wrapping_sub(0x8000)) < 0x1_0000 { (2, sda2) } else { (0, 0) };
                        let o = v.wrapping_sub(b);
                        match ty {
                            109 => {
                                let w = self.mem.r32(at);
                                self.mem.w32(at, w & 0xFFE0_0000 | r << 16 | o & 0xFFFF)
                            }
                            180 => self.mem.w16(at, o as u16),
                            181 => self.mem.w16(at, (o >> 16) as u16),
                            _ => self.mem.w16(at, (o.wrapping_add(0x8000) >> 16) as u16),
                        }
                    }
                    251 => self.mem.w16(at, (v.wrapping_sub(at).wrapping_add(0x8000) >> 16) as u16),
                    252 => self.mem.w16(at, (v.wrapping_sub(at) >> 16) as u16),
                    253 => self.mem.w16(at, v.wrapping_sub(at) as u16),
                    _ => {
                        let t = format!("relocation {ty} inconnue ({name}, import {import})");
                        self.warn(&t)
                    }
                }
            }
        }
        Ok(index)
    }

    /// ELF du Homebrew Launcher : segments à leur adresse, et table des adresses du système à 0x00801500.
    fn load_elf(&mut self, name: &str, d: &[u8]) -> Result<usize, String> {
        if be16(d, 0x10) != 2 {
            return Err(format!("{name} : ELF qui n'est pas un programme"));
        }
        let mut m = Module { name: name.to_string(), handle: 0x1000, refs: 1, entry: be32(d, 0x18), stack: 0x1_0000, elf: true, ..Default::default() };
        let (off, n) = (be32(d, 0x1C) as usize, be16(d, 0x2C) as usize);
        for i in 0..n {
            let h = off + 32 * i;
            if be32(d, h) != 1 {
                continue;
            }
            let (o, va, fs, ms) = (be32(d, h + 4) as usize, be32(d, h + 8), be32(d, h + 16), be32(d, h + 20));
            let b = d.get(o..o + fs as usize).ok_or("ELF tronqué")?;
            if self.mem.ptr(va, ms).is_none() {
                return Err(format!("{name} : segment hors de la mémoire ({va:08x})"));
            }
            self.mem.fill(va, 0, ms);
            self.mem.put(va, b);
            if va < MEM2 {
                m.text = (va, ms);
            } else {
                m.data = (va, ms);
                self.ld.data_next = self.ld.data_next.max((va + ms + 0xFFFF) & !0xFFFF);
            }
        }
        self.ld.code_next = self.ld.code_next.max(CODE);
        self.ld.data_next = self.ld.data_next.max(MEM2);
        let (a, b) = (self.stub("coreinit", "OSDynLoad_Acquire"), self.stub("coreinit", "OSDynLoad_FindExport"));
        self.mem.w32(0x0080_1500, a);
        self.mem.w32(0x0080_1504, b);
        self.ld.modules.push(m);
        Ok(self.ld.modules.len() - 1)
    }

    /// Adresse d'un symbole importé.
    pub fn import(&mut self, lib: &str, name: &str, data: bool) -> Result<u32, String> {
        if let Some(i) = self.ld.modules.iter().position(|m| !m.hle && m.name == lib) {
            let m = &self.ld.modules[i];
            if let Some(&a) = if data { m.data_exports.get(name) } else { m.exports.get(name) }.or(m.exports.get(name)).or(m.data_exports.get(name)) {
                return Ok(a);
            }
        } else if !self.has_lib(lib) {
            // Bibliothèque fournie avec le programme.
            let f = format!("/vol/code/{lib}.rpl");
            if let Some(d) = self.fs.read_all(&f) {
                let i = self.load_module(lib, &d)?;
                let m = &self.ld.modules[i];
                let a = m.exports.get(name).or(m.data_exports.get(name)).copied();
                return a.ok_or(format!("{lib} : symbole {name} absent"));
            }
        }
        if data {
            return Ok(self.data_import(lib, name));
        }
        Ok(self.stub(lib, name))
    }

    /// Variable exportée par une bibliothèque simulée.
    fn data_import(&mut self, lib: &str, name: &str) -> u32 {
        let key = format!("{lib}.{name}");
        if let Some(&a) = self.ld.vars.get(&key) {
            return a;
        }
        let a = self.sys_alloc(if name.starts_with("__atexit") || name.starts_with("environ") { 0x100 } else { 64 }, 16);
        self.ld.vars.insert(key, a);
        match name {
            "MEMAllocFromDefaultHeap" | "MEMAllocFromDefaultHeapEx" | "MEMFreeToDefaultHeap" => {
                let f = self.stub("coreinit", &format!("_{name}"));
                self.mem.w32(a, f);
            }
            "__gh_FOPEN_MAX" => self.mem.w32(a, 64),
            _ => {
                let s = format!("variable importée : {lib}.{name}");
                self.warn(&s)
            }
        }
        a
    }
}

/// __tls_get_addr : bloc du fil courant pour le module, alloué au premier accès.
fn tls_get_addr(os: &mut Os) {
    let p = os.a(0);
    let (module, off) = (os.mem.r32(p), os.mem.r32(p + 4));
    let t = os.cur();
    if let Some(&b) = os.threads[t].tls.get(&module) {
        return os.ret(b + off);
    }
    let Some(m) = os.ld.modules.iter().position(|m| m.tls_index == module && m.tls_size > 0) else { return os.ret(0) };
    let (n, al) = (os.ld.modules[m].tls_size, os.ld.modules[m].tls_align.max(8));
    super::heap::alloc_via(os, n, al, move |os, b| {
        let img = os.ld.modules[m].tls_image.clone();
        os.mem.put(b, &img);
        os.threads[t].tls.insert(module, b);
        os.ret(b + off)
    })
}

const ERR_NOT_FOUND: u32 = 0xBAD1_0015;

fn find_module(os: &mut Os, name: &str) -> Option<usize> {
    let n = lib_name(name.rsplit('/').next().unwrap_or(name));
    if let Some(i) = os.ld.modules.iter().position(|m| m.name == n) {
        os.ld.modules[i].refs += 1;
        return Some(i);
    }
    if os.has_lib(&n) && n != "os" {
        os.ld.next_handle += 1;
        let m = Module { name: n, handle: 0x1000 + os.ld.next_handle, hle: true, refs: 1, ..Default::default() };
        os.ld.modules.push(m);
        return Some(os.ld.modules.len() - 1);
    }
    // Dans code/, ou à côté du programme (« ~/wiiu/libs/x.rpl » du chargeur de programmes libres : carte SD).
    let sd = format!("/vol/external01/{}", name.trim_start_matches("~/"));
    let d = os.fs.read_all(&format!("/vol/code/{n}.rpl")).or_else(|| os.fs.read_all(&sd))?;
    let first = os.ld.modules.len();
    match os.load_module(&n, &d) {
        Ok(i) => {
            // Points d'entrée des modules ajoutés (rpl_entry(handle, 1)).
            for k in first..os.ld.modules.len() {
                let (e, h) = (os.ld.modules[k].entry, os.ld.modules[k].handle);
                if e != 0 {
                    os.call(e, &[h, 1], Box::new(|_, _| {}));
                }
            }
            Some(i)
        }
        Err(e) => {
            os.note(e);
            None
        }
    }
}

fn acquire(os: &mut Os) {
    let (n, out) = (os.a(0), os.a(1));
    let name = os.mem.str(n);
    os.ret(0);
    match find_module(os, &name) {
        Some(i) => os.mem.w32(out, os.ld.modules[i].handle),
        None => {
            os.mem.w32(out, 0);
            let s = format!("OSDynLoad_Acquire : {name} absent");
            os.warn(&s);
            os.ret(ERR_NOT_FOUND)
        }
    }
}

fn find_export(os: &mut Os) {
    let (h, data, n, out) = (os.a(0), os.a(1), os.a(2), os.a(3));
    let name = os.mem.str(n);
    let Some(i) = os.ld.modules.iter().position(|m| m.handle == h) else {
        os.mem.w32(out, 0);
        return os.ret(ERR_NOT_FOUND);
    };
    let m = &os.ld.modules[i];
    let a = if m.hle {
        let lib = m.name.clone();
        if data != 0 {
            os.data_import(&lib, &name)
        } else {
            os.stub(&lib, &name)
        }
    } else {
        m.exports.get(&name).or(m.data_exports.get(&name)).copied().unwrap_or(0)
    };
    os.mem.w32(out, a);
    os.ret(if a != 0 { 0 } else { 0xBAD1_0001 })
}

pub const TABLE: &[(&str, &str, Hle)] = &[
    ("coreinit", "__tls_get_addr", tls_get_addr),
    ("coreinit", "OSDynLoad_Acquire", acquire),
    ("coreinit", "OSDynLoad_AcquireContainingModule", |os| {
        let (p, out) = (os.a(0), os.a(2));
        let h = os.ld.modules.iter().find(|m| p.wrapping_sub(m.text.0) < m.text.1 || p.wrapping_sub(m.data.0) < m.data.1).map_or(0, |m| m.handle);
        os.mem.w32(out, h);
        os.ret(if h != 0 { 0 } else { ERR_NOT_FOUND })
    }),
    ("coreinit", "OSDynLoad_FindExport", find_export),
    ("coreinit", "OSDynLoad_Release", |os| {
        let h = os.a(0);
        if let Some(m) = os.ld.modules.iter_mut().find(|m| m.handle == h) {
            m.refs = m.refs.saturating_sub(1);
        }
        os.ret(0)
    }),
    ("coreinit", "OSDynLoad_IsModuleLoaded", |os| {
        let (n, out) = (os.a(0), os.a(1));
        let n = lib_name(&os.mem.str(n));
        let h = os.ld.modules.iter().find(|m| m.name == n).map_or(0, |m| m.handle);
        os.mem.w32(out, h);
        os.ret(if h != 0 { 0 } else { ERR_NOT_FOUND })
    }),
    ("coreinit", "OSDynLoad_SetAllocator", |os| {
        os.ld.alloc = (os.a(0), os.a(1));
        os.ret(0)
    }),
    ("coreinit", "OSDynLoad_GetAllocator", |os| {
        let (a, b) = (os.a(0), os.a(1));
        os.mem.w32(a, os.ld.alloc.0);
        os.mem.w32(b, os.ld.alloc.1);
        os.ret(0)
    }),
    ("coreinit", "OSDynLoad_SetTLSAllocator", |os| {
        os.ld.tls_alloc = (os.a(0), os.a(1));
        os.ret(0)
    }),
    ("coreinit", "OSDynLoad_GetTLSAllocator", |os| {
        let (a, b) = (os.a(0), os.a(1));
        os.mem.w32(a, os.ld.tls_alloc.0);
        os.mem.w32(b, os.ld.tls_alloc.1);
        os.ret(0)
    }),
    ("coreinit", "OSDynLoad_GetModuleName", |os| {
        let (h, p, n) = (os.a(0), os.a(1), os.a(2));
        let s = os.ld.modules.iter().find(|m| m.handle == h).map(|m| m.name.clone()).unwrap_or_default();
        let max = os.mem.r32(n);
        os.mem.put_str(p, &s, max);
        os.mem.w32(n, s.len() as u32 + 1);
        os.ret(0)
    }),
    ("coreinit", "OSDynLoad_GetNumberOfRPLs", |os| os.ret(0)),
    ("coreinit", "OSGetSymbolName", |os| {
        let (p, n) = (os.a(1), os.a(2));
        os.mem.put_str(p, "", n);
        os.ret(0)
    }),
    ("coreinit", "OSIsDebuggerPresent", |os| os.ret(0)),
    ("coreinit", "OSIsDebuggerInitialized", |os| os.ret(0)),
];

#[cfg(test)]
mod tests {
    #[test]
    fn noms() {
        assert_eq!(super::lib_name(".fimport_gx2"), "gx2");
        assert_eq!(super::lib_name("nn_act.rpl"), "nn_act");
        assert!(super::is_rpl(&{
            let mut d = vec![0u8; 0x40];
            d[..9].copy_from_slice(&[0x7F, b'E', b'L', b'F', 1, 2, 1, 0xCA, 0xFE]);
            d
        }));
    }
}
