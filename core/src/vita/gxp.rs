//! Fichiers GXP : paramètres, entrées et sorties, programmes d'une étape graphique.
use super::usse::{self, Program, Ty};
use crate::arm7::Mem;

#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub cat: u32,
    pub ty: u32,
    pub comps: u32,
    pub container: u32,
    pub semantic: u32,
    pub sem_index: u32,
    pub array: u32,
    pub res: u32,
}

/// Entrée d'un programme de pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Input {
    /// Valeur interpolée : source (0 position, 1-2 couleurs, 3 brouillard, 4-13 textures, 14 point), composantes.
    Var { src: u8, comps: u8, ty: Ty, pa: u32 },
    /// Texture lue d'avance : coordonnée, projection (0 aucune, 2 z, 3 w), genre du résultat.
    Tex { coord: u8, proj: u8, unit: u32, fmt: u8, pa: u32 },
}

pub struct Gxp {
    pub addr: u32,
    pub hash: u64,
    pub flags: u32,
    pub params: Vec<Param>,
    /// (numéro, premier SA, taille en mots).
    pub containers: Vec<(u32, u32, u32)>,
    pub literals: Vec<(u32, u32)>,
    /// (tampon, SA, décalage).
    pub ubufs: Vec<(u32, u32, u32)>,
    /// (SA, unité de texture).
    pub samplers: Vec<(u32, u32)>,
    pub buffer_flags: u32,
    pub default_size: u32,
    pub sa_count: u32,
    pub untyped: u64,
    pub literal_data: u32,
    pub primary: Program,
    pub secondary: Program,
    pub has_secondary: bool,
    /// Sorties d'un programme de sommets : (source, premier registre, composantes, demi-précision).
    pub outputs: Vec<(u8, u32, u32, bool)>,
    pub inputs: Vec<Input>,
    pub out_ty: u32,
    pub out_comps: u32,
    pub index_pa: u32,
    pub instance_pa: u32,
}

pub const FRAGMENT: u32 = 1;
pub const DISCARD: u32 = 1 << 3;
pub const DEPTH: u32 = 1 << 4;
pub const NATIVE: u32 = 1 << 6;
pub const INDEX_USED: u32 = 1 << 17;
pub const INSTANCE_USED: u32 = 1 << 18;

pub fn valid(m: &Mem, p: u32) -> bool {
    m.ok(p, 0x9C) && m.r32(p) & 0x00FF_FFFF == 0x0050_5847 && m.r32(p + 8) >= 0x9C && m.ok(p, m.r32(p + 8))
}

impl Gxp {
    pub fn parse(m: &Mem, p: u32) -> Option<Gxp> {
        if !valid(m, p) {
            return None;
        }
        let r = |o: u32| m.r32(p + o);
        let h = |a: u32| m.r16(a) as u32;
        let at = |o: u32| (p + o).wrapping_add(r(o));
        let size = r(8);
        let flags = r(0x14);
        let params = (0..r(0x24).min(512))
            .map(|i| {
                let q = at(0x28) + 16 * i;
                let w = m.r16(q + 4) as u32;
                Param {
                    name: m.cstr(q.wrapping_add(m.r32(q))),
                    cat: w & 15,
                    ty: w >> 4 & 15,
                    comps: w >> 8 & 15,
                    container: w >> 12 & 15,
                    semantic: m.r8(q + 6) as u32,
                    sem_index: m.r8(q + 7) as u32,
                    array: m.r32(q + 8),
                    res: m.r32(q + 12),
                }
            })
            .collect();
        let containers: Vec<(u32, u32, u32)> = (0..r(0x90).min(64)).map(|i| (h(at(0x94) + 8 * i), h(at(0x94) + 8 * i + 4), h(at(0x94) + 8 * i + 6))).collect();
        let cont = |k: u32| containers.iter().find(|c| c.0 == k).map(|c| c.1);
        let data = cont(19).unwrap_or(0);
        let lit_base = cont(16).unwrap_or(data);
        let literals = (0..r(0x70).min(1024)).map(|i| (lit_base + m.r32(at(0x74) + 8 * i), m.r32(at(0x74) + 8 * i + 4))).collect();
        let ubufs = (0..r(0x78).min(64)).map(|i| (h(at(0x7C) + 8 * i), data + h(at(0x7C) + 8 * i + 2), m.r32(at(0x7C) + 8 * i + 4))).collect();
        let samplers = (0..r(0x80).min(64))
            .filter_map(|i| {
                let l = h(at(0x84) + 4 * i);
                (l % 4 == 0).then(|| (data + h(at(0x84) + 4 * i + 2), l / 4))
            })
            .collect();
        let code = |a: u32, n: u32| -> Vec<u64> { (0..n.min(4096)).map(|i| m.r64(a + 8 * i)).collect() };
        let primary = usse::decode(&code(at(0x40), r(0x3C)), false);
        let (s0, s1) = (at(0x48), at(0x4C));
        let n2 = s1.wrapping_sub(s0) / 8;
        let has_secondary = s1 > s0 && n2 < 4096;
        let secondary = if has_secondary { usse::decode(&code(s0, n2), true) } else { Program::default() };
        let v = at(0x2C);
        let mut g = Gxp {
            addr: p,
            hash: crate::jit::hash_fast(m.slice(p, size)),
            flags,
            params,
            containers,
            literals,
            ubufs,
            samplers,
            buffer_flags: r(0x18),
            default_size: r(0x64),
            sa_count: h(p + 0x32),
            untyped: m.r64(v + 8),
            literal_data: at(0x68),
            primary,
            secondary,
            has_secondary,
            outputs: Vec::new(),
            inputs: Vec::new(),
            out_ty: 0,
            out_comps: 0,
            index_pa: m.r16(v + 28) as u32,
            instance_pa: m.r16(v + 30) as u32,
        };
        if flags & FRAGMENT == 0 {
            let (o1, o2, pack) = (m.r32(v + 16), m.r32(v + 20), m.r32(v + 24));
            let mut reg = 0;
            let mut add = |src: u8, n: u32, half: bool| {
                g.outputs.push((src, reg, n, half));
                reg += if half { n.div_ceil(2) } else { n };
            };
            add(0, 4, false);
            if o1 & 0x800 != 0 {
                add(1, 4, false);
            }
            if o1 & 0x400 != 0 {
                add(2, 4, false);
            }
            if o1 & 0x200 != 0 {
                add(3, 2, false);
            }
            for i in 0..10 {
                let c = o2 >> (3 * i) & 7;
                if c != 0 {
                    add(4 + i as u8, 2 + (c >> 1 & 1) + (c >> 2 & 1), pack >> i & 1 != 0);
                }
            }
            if o1 & 0x100 != 0 {
                add(14, 1, false);
            }
        } else {
            g.out_ty = m.r8(v + 10) as u32;
            g.out_comps = m.r8(v + 11) as u32;
            let n = m.r16(v + 12) as u32;
            let d = (v + 16).wrapping_add(m.r32(v + 16));
            let mut pa = 0;
            for i in 0..n.min(64) {
                let q = d + 16 * i;
                let (info, unit, size, comp) = (m.r32(q), m.r32(q + 4), m.r32(q + 8), m.r32(q + 12));
                let id = info & 0x4000_F000;
                if id != 0xF000 {
                    let src = if id & 0x4000_0000 != 0 {
                        14
                    } else {
                        match id >> 12 {
                            0xD => 0,
                            0xA => 1,
                            0xB => 2,
                            0xC => 3,
                            k @ 0..=9 => 4 + k as u8,
                            _ => 0,
                        }
                    };
                    let color = matches!(id, 0xA000 | 0xB000);
                    let ty = match info & 0x3010_0000 {
                        0x2000_0000 => Ty::F16,
                        0x1000_0000 => Ty::C10,
                        0x10_0000 if color => Ty::F32,
                        0x10_0000 => Ty::U8,
                        _ if color => Ty::U8,
                        _ => Ty::F32,
                    };
                    g.inputs.push(Input::Var { src, comps: (info >> 22 & 3) as u8 + 1, ty, pa });
                    pa += (size >> 4 & 3) + 1;
                }
                let t = info & 0x40F;
                if t != 0xF {
                    let coord = if t == 0x400 { 14 } else { 4 + (t & 15) as u8 };
                    let proj = match info & 0x300 {
                        0x300 => 2,
                        0x200 => 3,
                        _ => 0,
                    };
                    g.inputs.push(Input::Tex { coord, proj, unit, fmt: (comp >> 4 & 3) as u8, pa });
                    pa += (size >> 6 & 3) + 1;
                }
            }
        }
        Some(g)
    }
    /// Adresse d'un paramètre.
    pub fn param_addr(&self, m: &Mem, i: u32) -> u32 {
        (self.addr + 0x28).wrapping_add(m.r32(self.addr + 0x28)) + 16 * i
    }
    pub fn cube(&self, unit: u32) -> bool {
        self.params.iter().any(|p| p.cat == 2 && p.res == unit && p.sem_index & 0x10 != 0)
    }
}
