//! Exécutables de la PS Vita : ELF et SELF non chiffrés (vitasdk : segments en clair ou compressés), relocations,
//! tables d'exportation et d'importation. Les fichiers chiffrés sont refusés.
use crate::arm7::Mem;

pub struct Segment {
    pub kind: u32,
    pub vaddr: u32,
    pub data: Vec<u8>,
    pub memsz: u32,
    pub align: u32,
    pub flags: u32,
}

pub struct Image {
    pub kind: u16,
    pub entry: u32,
    pub segs: Vec<Segment>,
}

fn u16_(d: &[u8], o: usize) -> u32 {
    d.get(o..o + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]) as u32)
}
fn u32_(d: &[u8], o: usize) -> u32 {
    d.get(o..o + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}
fn u64_(d: &[u8], o: usize) -> u64 {
    u32_(d, o) as u64 | (u32_(d, o + 4) as u64) << 32
}

pub const MSG_PKG: &str = "fichier PKG chiffré : non géré. Seuls les programmes en clair sont acceptés (homebrew VPK, VELF, ELF, dossier d'application déjà déchiffré).";
pub const MSG_PUP: &str = "mise à jour du firmware (PUP) chiffrée : non gérée, et inutile (le noyau est simulé).";
pub const MSG_SELF: &str = "exécutable SELF chiffré : non géré. Seuls les programmes en clair sont acceptés (homebrew, ou application déjà déchiffrée).";

/// Formats chiffrés reconnus à leur en-tête.
pub fn refuse(d: &[u8]) -> Option<&'static str> {
    match d {
        [0x7F, b'P', b'K', b'G', ..] => Some(MSG_PKG),
        [b'S', b'C', b'E', b'U', b'F', ..] => Some(MSG_PUP),
        _ => None,
    }
}

pub fn parse(d: &[u8]) -> Result<Image, String> {
    if let Some(m) = refuse(d) {
        return Err(m.into());
    }
    if d.starts_with(b"SCE\0") {
        return parse_self(d);
    }
    if d.starts_with(b"\x7FELF") {
        return parse_elf(d, d, None);
    }
    Err("ni ELF ni SELF".into())
}

fn parse_self(d: &[u8]) -> Result<Image, String> {
    if u16_(d, 10) != 1 {
        return Err("fichier SCE qui n'est pas un exécutable".into());
    }
    let elf = u64_(d, 0x40) as usize;
    let phdr = u64_(d, 0x48) as usize;
    let info = u64_(d, 0x58) as usize;
    if elf >= d.len() || phdr >= d.len() || info >= d.len() {
        return Err("SELF tronqué".into());
    }
    let n = u16_(d, elf + 44) as usize;
    for i in 0..n {
        // 1 : chiffré, 2 : en clair.
        if u64_(d, info + 32 * i + 24) != 2 && u32_(d, phdr + 32 * i + 16) != 0 {
            return Err(MSG_SELF.into());
        }
    }
    parse_elf(&d[elf..], d, Some((phdr, info)))
}

fn parse_elf(h: &[u8], d: &[u8], sce: Option<(usize, usize)>) -> Result<Image, String> {
    if u16_(h, 18) != 40 || h.get(4) != Some(&1) {
        return Err("ELF d'un autre processeur que l'ARM 32 bits".into());
    }
    let n = u16_(h, 44) as usize;
    let mut segs = Vec::new();
    for i in 0..n {
        let p = match sce {
            Some((ph, _)) => ph + 32 * i,
            None => u32_(h, 28) as usize + 32 * i,
        };
        let (kind, off, vaddr, filesz, memsz, flags, align) = (u32_(d, p), u32_(d, p + 4) as usize, u32_(d, p + 8), u32_(d, p + 16) as usize, u32_(d, p + 20), u32_(d, p + 24), u32_(d, p + 28));
        let data = match sce {
            Some((_, info)) if filesz > 0 => {
                let s = info + 32 * i;
                let (o, l, comp) = (u64_(d, s) as usize, u64_(d, s + 8) as usize, u64_(d, s + 16));
                let raw = d.get(o..o.saturating_add(l)).ok_or("SELF tronqué")?;
                if comp == 2 {
                    // zlib : deux octets d'en-tête.
                    crate::arcade::romset::inflate(raw.get(2..).unwrap_or(&[]), filesz).ok_or("segment compressé illisible")?
                } else {
                    raw.to_vec()
                }
            }
            _ if filesz > 0 => d.get(off..off.saturating_add(filesz)).ok_or("ELF tronqué")?.to_vec(),
            _ => Vec::new(),
        };
        if data.len() as u64 > memsz as u64 && kind == 1 {
            return Err("segment plus grand que sa mémoire".into());
        }
        segs.push(Segment { kind, vaddr, data, memsz, align, flags });
    }
    Ok(Image { kind: u16_(h, 16) as u16, entry: u32_(h, 24), segs })
}

/// Applique une relocation ARM à `at` : S + A déjà ajoutés.
pub fn apply(m: &Mem, code: u32, at: u32, value: u32) -> Result<(), String> {
    let imm16 = |v: u32| (v & 0xFFF) | (v & 0xF000) << 4;
    let thumb16 = |h: u32, v: u32| -> u32 {
        // i:imm4:imm3:imm8 répartis sur deux demi-mots.
        let (lo, hi) = (h & 0xFBF0, h >> 16 & 0x8F00);
        (lo | (v >> 11 & 1) << 10 | v >> 12 & 15) | (hi | (v >> 8 & 7) << 12 | v & 0xFF) << 16
    };
    let w = m.r32(at);
    match code {
        0 | 40 => {}
        2 | 38 => m.w32(at, value),
        3 | 41 => m.w32(at, value.wrapping_sub(at)),
        42 => m.w32(at, w & 0x8000_0000 | value.wrapping_sub(at) & 0x7FFF_FFFF),
        28 | 29 => {
            // BL/B : vers du Thumb, BL devient BLX.
            let o = value.wrapping_sub(at);
            if code == 28 && value & 1 != 0 {
                m.w32(at, 0xFA00_0000 | (o >> 1 & 1) << 24 | (o >> 2 & 0xFF_FFFF));
            } else {
                m.w32(at, w & 0xFF00_0000 | (o >> 2 & 0xFF_FFFF));
            }
        }
        10 => {
            let o = value.wrapping_sub(if value & 1 != 0 { at } else { at & !3 });
            let (s, i1, i2) = (o >> 24 & 1, o >> 23 & 1, o >> 22 & 1);
            let (j1, j2) = ((i1 ^ 1) ^ s, (i2 ^ 1) ^ s);
            let h = 0xF000 | s << 10 | (o >> 12 & 0x3FF);
            let l = if value & 1 != 0 { 0xD000 } else { 0xC000 } | j1 << 13 | j2 << 11 | (o >> 1 & 0x7FF);
            m.w32(at, h | l << 16);
        }
        43 => m.w32(at, w & 0xFFF0_F000 | imm16(value & 0xFFFF)),
        44 => m.w32(at, w & 0xFFF0_F000 | imm16(value >> 16)),
        47 => m.w32(at, thumb16(w, value & 0xFFFF)),
        48 => m.w32(at, thumb16(w, value >> 16)),
        _ => return Err(format!("relocation {code} non gérée")),
    }
    Ok(())
}

/// Relocations d'un segment PT_SCE_RELA ; `bases` : adresse de chaque segment du fichier.
pub fn relocate(m: &Mem, d: &[u8], bases: &[u32]) -> Result<(), String> {
    let mut at = 0;
    let base = |i: u32| bases.get(i as usize).copied().ok_or_else(|| "relocation vers un segment absent".to_string());
    while at + 8 <= d.len() {
        let w = u32_(d, at);
        let (sym, code, dat) = (w >> 4 & 15, w >> 8 & 255, w >> 16 & 15);
        if w & 15 == 1 {
            let x = u32_(d, at + 4);
            let off = w >> 20 | (x & 0xF_FFFF) << 12;
            apply(m, code, base(dat)?.wrapping_add(off), base(sym)?.wrapping_add(x >> 20))?;
            at += 8;
        } else {
            if at + 12 > d.len() {
                break;
            }
            let (add, off) = (u32_(d, at + 4), u32_(d, at + 8));
            let target = base(sym)?.wrapping_add(add);
            let p = base(dat)?.wrapping_add(off);
            apply(m, code, p, target)?;
            // Deuxième relocation de la même entrée (MOVT après MOVW).
            let (code2, dist) = (w >> 20 & 255, w >> 28 & 15);
            if code2 != 0 {
                apply(m, code2, p.wrapping_add(2 * dist), target)?;
            }
            at += 12;
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Default)]
pub struct Lib {
    pub nid: u32,
    pub name: String,
    pub flags: u32,
    /// (NID, adresse) : fonctions, puis variables.
    pub funcs: Vec<(u32, u32)>,
    pub vars: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, Default)]
pub struct Info {
    pub addr: u32,
    pub name: String,
    pub attr: u32,
    pub nid: u32,
    pub start: u32,
    pub stop: u32,
    pub tls: (u32, u32, u32),
    pub exidx: (u32, u32),
    pub extab: (u32, u32),
    pub exports: Vec<Lib>,
    pub imports: Vec<Lib>,
    pub process_param: u32,
}

const NID_START: u32 = 0x935C_D196;
const NID_STOP: u32 = 0x79F8_E492;
const NID_PARAM: u32 = 0x70FB_A1E7;

/// Lit l'en-tête du module à `addr` ; `seg` : adresse du segment dont les décalages partent.
pub fn read_info(m: &Mem, addr: u32, seg: u32) -> Info {
    let r = |o: u32| m.r32(addr.wrapping_add(o));
    let opt = |v: u32| if v == 0xFFFF_FFFF { 0 } else { seg.wrapping_add(v) };
    let mut i = Info {
        addr,
        attr: m.r16(addr) as u32,
        name: m.cstr(addr + 4).chars().take(27).collect(),
        nid: r(0x34),
        start: opt(r(0x44)),
        stop: opt(r(0x48)),
        tls: (if r(0x38) != 0 { seg.wrapping_add(r(0x38)) } else { 0 }, r(0x3C), r(0x40)),
        exidx: (opt(r(0x4C)), opt(r(0x50))),
        extab: (opt(r(0x54)), opt(r(0x58))),
        ..Default::default()
    };
    let table = |nids: u32, entries: u32, n: u32| -> Vec<(u32, u32)> { (0..n).map(|k| (m.r32(nids.wrapping_add(4 * k)), m.r32(entries.wrapping_add(4 * k)))).collect() };
    let (top, end) = (seg.wrapping_add(r(0x24)), seg.wrapping_add(r(0x28)));
    let mut p = top;
    while p < end {
        let size = m.r8(p) as u32;
        if size < 0x1C {
            break;
        }
        let (nf, nv) = (m.r16(p + 6) as u32, m.r32(p + 8));
        let (nids, ents) = (m.r32(p + size - 8), m.r32(p + size - 4));
        let lib_nid = m.r32(p + 16);
        let name = m.r32(p + 20);
        let funcs = table(nids, ents, nf);
        let vars = table(nids.wrapping_add(4 * nf), ents.wrapping_add(4 * nf), nv);
        if m.r16(p + 4) & 0x8000 != 0 {
            for &(n, a) in &funcs {
                match n {
                    NID_START => i.start = a,
                    NID_STOP => i.stop = a,
                    _ => {}
                }
            }
            for &(n, a) in &vars {
                if n == NID_PARAM {
                    i.process_param = a;
                }
            }
        }
        i.exports.push(Lib { nid: lib_nid, name: if name != 0 { m.cstr(name) } else { String::new() }, flags: m.r16(p + 4) as u32, funcs, vars });
        p += size;
    }
    let (top, end) = (seg.wrapping_add(r(0x2C)), seg.wrapping_add(r(0x30)));
    let mut p = top;
    while p < end {
        let size = m.r8(p) as u32;
        let (nf, nv) = (m.r16(p + 6) as u32, m.r16(p + 8) as u32);
        let (nid, name, fn_, fe, vn, ve) = match size {
            0x34 => (m.r32(p + 16), m.r32(p + 20), m.r32(p + 28), m.r32(p + 32), m.r32(p + 36), m.r32(p + 40)),
            0x24 => (m.r32(p + 12), m.r32(p + 16), m.r32(p + 20), m.r32(p + 24), m.r32(p + 28), m.r32(p + 32)),
            _ => break,
        };
        i.imports.push(Lib { nid, name: if name != 0 { m.cstr(name) } else { String::new() }, flags: m.r16(p + 4) as u32, funcs: table(fn_, fe, nf), vars: table(vn, ve, nv) });
        p += size;
    }
    i
}

/// Importation d'une variable : relocations vers son adresse.
pub fn link_var(m: &Mem, table: u32, value: u32, bases: &[u32]) -> Result<(), String> {
    let head = m.r32(table);
    let end = table.wrapping_add(head >> 4);
    let mut p = table.wrapping_add(4);
    while p < end {
        let w = m.r32(p);
        let seg = bases.get((w >> 4 & 15) as usize).copied().unwrap_or(0);
        let code = w >> 8 & 255;
        match w & 15 {
            1 => {
                apply(m, code, seg.wrapping_add(m.r32(p + 4)), value.wrapping_add((w >> 16) as i16 as i32 as u32))?;
                p += 8;
            }
            2 => {
                apply(m, code, seg.wrapping_add(m.r32(p + 4)), value.wrapping_add(m.r32(p + 8)))?;
                p += 12;
            }
            k => return Err(format!("relocation de variable de genre {k}")),
        }
    }
    Ok(())
}
