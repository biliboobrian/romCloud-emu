//! Chargement des programmes : ELF et PRX en clair (relogements, imports et exports par NID), PBP, disque.
use std::path::Path;

use super::disc::{sfo, Disc};
use super::hle::{Module, Obj, State};
use super::{Psp, USER_BASE};

const SHT_PRXRELOC: u32 = 0x7000_00A0;

struct Elf<'a> {
    d: &'a [u8],
}
impl Elf<'_> {
    fn u32(&self, o: usize) -> u32 {
        self.d.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0)
    }
    fn u16(&self, o: usize) -> u32 {
        self.d.get(o..o + 2).map(|b| u16::from_le_bytes(b.try_into().unwrap()) as u32).unwrap_or(0)
    }
}

impl Psp {
    /// Charge et démarre le fichier (jeu ou programme).
    pub fn boot(&mut self, path: &Path) -> Result<(), String> {
        let mut head = [0u8; 4];
        {
            use std::io::Read;
            let mut f = std::fs::File::open(path).map_err(|e| format!("{} : {e}", path.display()))?;
            let _ = f.read_exact(&mut head);
        }
        self.k.host_dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let (data, arg) = match &head {
            b"\x7fELF" => (std::fs::read(path).map_err(|e| e.to_string())?, format!("host0:/{name}")),
            b"\0PBP" => {
                let d = std::fs::read(path).map_err(|e| e.to_string())?;
                let at = |i: usize| u32::from_le_bytes(d[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize;
                if let Some(s) = d.get(at(0)..at(1)) {
                    self.title = sfo(s, "TITLE").unwrap_or_default();
                }
                self.k.ms_boot = Some(self.k.host_dir.clone());
                (d.get(at(6)..at(7)).unwrap_or(&[]).to_vec(), "ms0:/PSP/GAME/HOMEBREW/EBOOT.PBP".into())
            }
            b"~PSP" => return Err("programme chiffré : non géré".into()),
            _ => {
                let mut disc = Disc::open(path)?;
                if let Some(s) = disc.read_file("PSP_GAME/PARAM.SFO") {
                    self.title = sfo(&s, "TITLE").unwrap_or_default();
                    self.k.disc_id = sfo(&s, "DISC_ID").unwrap_or_default();
                }
                let plain = |d: &Vec<u8>| d.starts_with(b"\x7fELF");
                let eboot = disc.read_file("PSP_GAME/SYSDIR/EBOOT.BIN").ok_or("image de disque sans programme PSP")?;
                let (d, n) = if plain(&eboot) {
                    (eboot, "EBOOT.BIN")
                } else {
                    let b = disc.read_file("PSP_GAME/SYSDIR/BOOT.BIN").unwrap_or_default();
                    if !plain(&b) {
                        return Err("programme du jeu chiffré (EBOOT.BIN) et BOOT.BIN vide : non géré".into());
                    }
                    (b, "BOOT.BIN")
                };
                let _ = n;
                self.k.disc = Some(disc);
                (d, "disc0:/PSP_GAME/SYSDIR/EBOOT.BIN".to_string())
            }
        };
        if self.title.is_empty() {
            self.title = name;
        }
        self.k.boot_path = arg.clone();
        self.k.cwd = match arg.rfind('/') {
            Some(i) => arg[..i].to_string(),
            None => "ms0:".into(),
        };
        let ms = self.ms_root();
        for d in ["PSP/GAME", "PSP/SAVEDATA"] {
            let _ = std::fs::create_dir_all(ms.join(d));
        }
        let id = self.load_module(&data, &arg)?;
        self.k.main_module = id;
        self.start_main(id, &arg);
        Ok(())
    }

    /// Charge un ELF ; rend l'identifiant du module.
    pub fn load_module(&mut self, data: &[u8], path: &str) -> Result<u32, String> {
        let e = Elf { d: data };
        if !data.starts_with(b"\x7fELF") || e.u16(18) != 8 {
            return Err(if data.starts_with(b"~PSP") || data.starts_with(b"~SCE") { "module chiffré".into() } else { "pas un programme PSP".into() });
        }
        let prx = e.u16(16) == 0xFFA0;
        let (phoff, phnum, phsize) = (e.u32(28) as usize, e.u16(44) as usize, e.u16(42) as usize);
        let (shoff, shnum, shsize) = (e.u32(32) as usize, e.u16(48) as usize, e.u16(46) as usize);
        let ph = |i: usize, f: usize| e.u32(phoff + i * phsize + 4 * f);
        // Taille en mémoire.
        let (mut lo, mut hi) = (u32::MAX, 0);
        for i in 0..phnum {
            if ph(i, 0) == 1 && ph(i, 5) > 0 {
                lo = lo.min(ph(i, 2));
                hi = hi.max(ph(i, 2).wrapping_add(ph(i, 5)));
            }
        }
        if lo >= hi {
            return Err("aucun segment".into());
        }
        let base = if prx {
            let a = self.k.user.alloc(hi, 256, super::hle::Where::Low, "module").ok_or("plus de mémoire pour le module")?;
            a
        } else {
            let start = lo & !0xFF;
            self.k.user.alloc_at(start, hi - start, "ELF/module");
            0
        };
        let mut segs: Vec<u32> = Vec::new();
        for i in 0..phnum {
            let t = ph(i, 0);
            segs.push(base.wrapping_add(ph(i, 2)));
            if t != 1 {
                continue;
            }
            let (off, va, fs, ms) = (ph(i, 1) as usize, base.wrapping_add(ph(i, 2)), ph(i, 4) as usize, ph(i, 5));
            let n = fs.min(data.len().saturating_sub(off));
            self.mem.slice(va, ms).fill(0);
            self.mem.write(va, &data[off..off + n]);
        }
        if prx {
            // Les mêmes relogements peuvent figurer en segment et en sections : une seule fois.
            let in_segment = (0..phnum).any(|i| ph(i, 0) & !1 == 0x7000_00A0 && ph(i, 4) > 0);
            for i in 0..if in_segment { 0 } else { shnum } {
                let sh = |f: usize| e.u32(shoff + i * shsize + 4 * f);
                if sh(1) == SHT_PRXRELOC {
                    self.reloc_a(&data[(sh(4) as usize).min(data.len())..((sh(4) + sh(5)) as usize).min(data.len())], &segs);
                }
            }
            for i in 0..phnum {
                let t = ph(i, 0);
                let part = &data[(ph(i, 1) as usize).min(data.len())..((ph(i, 1) + ph(i, 4)) as usize).min(data.len())];
                if t == 0x7000_00A0 {
                    self.reloc_a(part, &segs);
                } else if t == 0x7000_00A1 {
                    self.reloc_b(part, &segs);
                }
            }
        }
        let mut info = base.wrapping_add((ph(0, 3) & 0x7FFF_FFFF).wrapping_sub(ph(0, 1))).wrapping_add(ph(0, 2));
        // Section nommée, sinon position donnée par le premier segment.
        let strs = e.u32(shoff + e.u16(50) as usize * shsize + 16) as usize;
        for i in 0..shnum {
            let sh = |f: usize| e.u32(shoff + i * shsize + 4 * f);
            let n = strs + sh(0) as usize;
            if data.get(n..n + 21) == Some(&b".rodata.sceModuleInfo"[..]) {
                info = base.wrapping_add(sh(3));
            }
        }
        let m = &self.mem;
        let name = String::from_utf8_lossy(m.slice(info + 4, 28)).trim_end_matches('\0').to_string();
        let gp = m.r32(info + 32);
        let (ent, ent_end, stub, stub_end) = (m.r32(info + 36), m.r32(info + 40), m.r32(info + 44), m.r32(info + 48));
        let attr = m.r16(info) as u32;
        let ver = m.r16(info + 2) as u32;
        let mut module = Module {
            name: name.clone(),
            path: path.into(),
            attr,
            version: ver,
            gp,
            base: base.wrapping_add(lo),
            size: hi - if prx { 0 } else { lo },
            entry: base.wrapping_add(e.u32(24)),
            start: 0,
            stop: 0,
            start_params: 0,
            stop_params: 0,
            status: 4,
            block: if prx { base } else { lo & !0xFF },
            segs: (0..phnum).filter(|&i| ph(i, 0) == 1).map(|i| (base.wrapping_add(ph(i, 2)), ph(i, 5))).collect(),
            fake: false,
            text: ph(0, 4),
            bss: 0,
            data: 0,
        };
        if e.u32(24) == u32::MAX {
            module.entry = 0;
        }
        // Exports.
        let mut p = ent;
        while p < ent_end && p != 0 {
            let words = self.mem.r8(p + 8) as u32;
            let (nv, nf) = (self.mem.r8(p + 9) as u32, self.mem.r16(p + 10) as u32);
            let res = self.mem.r32(p + 12);
            let lib = match self.mem.r32(p) {
                0 => String::new(),
                a => self.mem.cstr(a).unwrap_or_default(),
            };
            for i in 0..nf + nv {
                let nid = self.mem.r32(res + 4 * i);
                let addr = self.mem.r32(res + 4 * (nf + nv + i));
                if lib.is_empty() {
                    match nid {
                        0xD632_ACDB => module.start = addr,
                        0xCEE8_593C => module.stop = addr,
                        0x0F7C_276C => module.start_params = addr,
                        0xCF0C_C697 => module.stop_params = addr,
                        _ => {}
                    }
                } else if i < nf {
                    self.exports.insert((lib.clone(), nid), addr);
                    // Imports déjà posés par d'autres modules : saut vers la fonction.
                    if let Some(&k) = self.import_index.get(&(lib.clone(), nid)) {
                        for a in self.imports[k as usize].stubs.clone() {
                            self.mem.w32(a, 2 << 26 | (addr >> 2) & 0x03FF_FFFF);
                            self.mem.w32(a + 4, 0);
                        }
                    }
                }
            }
            p += 4 * words.max(4);
        }
        // Imports.
        let mut p = stub;
        while p < stub_end && p != 0 {
            let words = self.mem.r8(p + 8) as u32;
            let nf = self.mem.r16(p + 10) as u32;
            let lib = self.mem.cstr(self.mem.r32(p)).unwrap_or_default();
            let (nids, stubs) = (self.mem.r32(p + 12), self.mem.r32(p + 16));
            for i in 0..nf {
                let nid = self.mem.r32(nids + 4 * i);
                let at = stubs + 8 * i;
                let k = self.import(&lib, nid);
                self.imports[k as usize].stubs.push(at);
                if let Some(&a) = self.exports.get(&(lib.clone(), nid)) {
                    self.mem.w32(at, 2 << 26 | (a >> 2) & 0x03FF_FFFF);
                    self.mem.w32(at + 4, 0);
                } else {
                    self.mem.w32(at, 0x03E0_0008);
                    self.mem.w32(at + 4, k << 6 | 0xC);
                }
            }
            p += 4 * words.max(5);
        }
        self.e.invalidate_all();
        Ok(self.new_obj(Obj::Module(Box::new(module))))
    }

    /// Fonction importée (numéro d'appel système).
    pub fn import(&mut self, lib: &str, nid: u32) -> u32 {
        if let Some(&k) = self.import_index.get(&(lib.to_string(), nid)) {
            return k;
        }
        let (name, f) = match self.table.get(&nid) {
            Some(&(n, f)) => (n.to_string(), Some(f)),
            None => (format!("{nid:08x}"), None),
        };
        let k = self.imports.len() as u32;
        let forbidden = (name.starts_with("sceKernelCreate") || name.starts_with("sceKernelDelete")) && !name.contains("Callback");
        self.imports.push(super::hle::Import { forbidden, lib: lib.into(), nid, name, f, stubs: Vec::new(), calls: 0 });
        self.import_index.insert((lib.into(), nid), k);
        k
    }

    /// Relogements simples (adresse, type et segments).
    fn reloc_a(&mut self, d: &[u8], segs: &[u32]) {
        let n = d.len() / 8;
        let at = |i: usize| (u32::from_le_bytes(d[8 * i..8 * i + 4].try_into().unwrap()), u32::from_le_bytes(d[8 * i + 4..8 * i + 8].try_into().unwrap()));
        for i in 0..n {
            let (off, info) = at(i);
            let kind = info & 0xFF;
            let seg = |k: u32| segs.get(k as usize).copied().unwrap_or(0);
            let addr = seg(info >> 8 & 0xFF).wrapping_add(off);
            let rel = seg(info >> 16 & 0xFF);
            let op = self.mem.r32(addr);
            match kind {
                // R_MIPS_16, R_MIPS_LO16
                1 | 6 => self.mem.w32(addr, op & 0xFFFF_0000 | op.wrapping_add(rel) & 0xFFFF),
                2 => self.mem.w32(addr, op.wrapping_add(rel)),
                4 => self.mem.w32(addr, op & 0xFC00_0000 | op.wrapping_add(rel >> 2) & 0x03FF_FFFF),
                5 => {
                    // HI16 : la retenue dépend du LO16 qui suit.
                    let mut v = op << 16;
                    for j in i + 1..n {
                        let (o2, i2) = at(j);
                        if matches!(i2 & 0xFF, 1 | 6) {
                            let lo = self.mem.r32(seg(i2 >> 8 & 0xFF).wrapping_add(o2));
                            v = v.wrapping_add(lo as u16 as i16 as i32 as u32);
                            break;
                        }
                    }
                    v = v.wrapping_add(rel);
                    let hi = (v >> 16) + (v >> 15 & 1);
                    self.mem.w32(addr, op & 0xFFFF_0000 | hi & 0xFFFF);
                }
                _ => {}
            }
        }
    }

    /// Relogements compressés (type B, programmes récents).
    fn reloc_b(&mut self, d: &[u8], segs: &[u32]) {
        if d.len() < 8 {
            return;
        }
        let (p1, p2) = (d[2] as u32, d[3] as u32);
        let (t1s, t2s) = (d[4] as usize, d.get(4 + d[4] as usize).copied().unwrap_or(0) as usize);
        let t1 = &d[4..];
        let t2 = &d[4 + t1s..];
        let mut pos = 4 + t1s + t2s;
        let nbits = |p: u32| p;
        let (fb, sb) = (nbits(p1), nbits(p2));
        let (mut off, mut off_seg, mut lo16) = (0u32, 0u32, 0u32);
        let mut hi_pending = 0u32;
        // Nombre de bits de l'indice de segment.
        let mut sbits = 1;
        while (1usize << sbits) < segs.len() {
            sbits += 1;
        }
        let _ = sbits;
        let u16_at = |p: usize| d.get(p..p + 2).map(|b| u16::from_le_bytes(b.try_into().unwrap()) as u32).unwrap_or(0);
        while pos + 2 <= d.len() {
            let cmd = u16_at(pos);
            pos += 2;
            let f_idx = (cmd & ((1 << fb) - 1)) as usize;
            let flag = t1.get(1 + f_idx).copied().unwrap_or(0) as u32;
            let seg_bits = p2;
            let _ = sb;
            let seg = (cmd >> fb) & ((1 << seg_bits) - 1);
            if flag & 1 == 0 {
                // Nouvelle position.
                off_seg = seg;
                if flag & 6 == 0 {
                    off = cmd >> (fb + seg_bits);
                } else {
                    off = u16_at(pos) | u16_at(pos + 2) << 16;
                    pos += 4;
                }
                continue;
            }
            let t_bits = {
                let n = t2[0] as usize - 1;
                let mut b = 0;
                while (1usize << b) < n {
                    b += 1;
                }
                b as u32
            };
            let kind_idx = (cmd >> (fb + seg_bits)) & ((1 << t_bits) - 1);
            let kind = t2.get(1 + kind_idx as usize).copied().unwrap_or(0) as u32;
            let rest = cmd >> (fb + seg_bits + t_bits);
            let width = 16 - (fb + seg_bits + t_bits);
            match flag & 6 {
                0 => {
                    let mut delta = rest;
                    if delta >> (width - 1) & 1 != 0 {
                        delta |= u32::MAX << width;
                    }
                    off = off.wrapping_add(delta);
                }
                2 => {
                    let mut delta = rest;
                    if delta >> (width - 1) & 1 != 0 {
                        delta |= u32::MAX << width;
                    }
                    off = off.wrapping_add(delta << 16 | u16_at(pos));
                    pos += 2;
                }
                _ => {
                    off = u16_at(pos) | u16_at(pos + 2) << 16;
                    pos += 4;
                }
            }
            match flag & 0x38 {
                0 => lo16 = 0,
                0x10 => {
                    lo16 = u16_at(pos);
                    pos += 2;
                }
                _ => {}
            }
            let s = |k: u32| segs.get(k as usize).copied().unwrap_or(0);
            let rel = s(seg);
            let addr = s(off_seg).wrapping_add(off);
            let op = self.mem.r32(addr);
            match kind {
                0 => {}
                2 => self.mem.w32(addr, op.wrapping_add(rel)),
                3 => self.mem.w32(addr, op & 0xFC00_0000 | op.wrapping_add(rel >> 2) & 0x03FF_FFFF),
                6 => self.mem.w32(addr, 2 << 26 | op.wrapping_add(rel >> 2) & 0x03FF_FFFF),
                7 => self.mem.w32(addr, 3 << 26 | op.wrapping_add(rel >> 2) & 0x03FF_FFFF),
                4 => {
                    let v = (op << 16).wrapping_add(lo16 as u16 as i16 as i32 as u32).wrapping_add(rel);
                    hi_pending = v;
                    let hi = (v >> 16) + (v >> 15 & 1);
                    self.mem.w32(addr, op & 0xFFFF_0000 | hi & 0xFFFF);
                }
                1 | 5 => self.mem.w32(addr, op & 0xFFFF_0000 | op.wrapping_add(rel) & 0xFFFF),
                _ => {}
            }
            let _ = hi_pending;
        }
    }

    /// Crée et démarre le fil principal du module chargé.
    pub fn start_main(&mut self, id: u32, arg: &str) {
        let Some(Obj::Module(m)) = self.objs.get(&id) else { return };
        let entry = if m.start != 0 { m.start } else { m.entry };
        let (gp, params, attr) = (m.gp, m.start_params, m.attr);
        let (mut prio, mut stack, mut tattr) = (0x20, 0x4_0000, 0);
        if params != 0 {
            let n = self.mem.r32(params);
            if n >= 1 {
                prio = self.mem.r32(params + 4);
            }
            if n >= 2 {
                stack = self.mem.r32(params + 8);
            }
            if n >= 3 {
                tattr = self.mem.r32(params + 12);
            }
        }
        let _ = attr;
        let Ok(t) = self.create_thread("root", entry, prio, stack.max(0x1000), tattr | 0x8000_00FF, gp) else { return };
        let mut a = arg.as_bytes().to_vec();
        a.push(0);
        self.start_thread_raw(t, &a);
        self.thread_mut(t).unwrap().module = id;
        if let Some(Obj::Module(m)) = self.objs.get_mut(&id) {
            m.status = 1;
        }
    }
}

/// Mémoire : partitions utilisateur et noyau.
pub fn default_state() -> State {
    let mut s = State::new();
    s.user = super::hle::Heap::new(USER_BASE, 0x0180_0000);
    s
}
