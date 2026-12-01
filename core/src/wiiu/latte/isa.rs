//! Microcode R700 des nuanceurs : décodage en une suite d'instructions de contrôle, de groupes ALU et de lectures.
//! Encodage d'après le manuel AMD « R600-Family Instruction Set Architecture » et les numéros d'opération de Mesa.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Src {
    /// 0-127 registre, 128-191 caches de constantes, 248-255 valeurs spéciales, 256-511 fichier de constantes.
    pub sel: u32,
    pub chan: u32,
    pub rel: bool,
    pub neg: bool,
    pub abs: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Alu {
    /// Opération à deux opérandes, ou 0x1000 + opération à trois.
    pub op: u32,
    pub src: [Src; 3],
    pub index: u32,
    pub pred: u32,
    pub update_exec: bool,
    pub update_pred: bool,
    pub write: bool,
    pub omod: u32,
    pub dst: u32,
    pub dst_rel: bool,
    pub chan: u32,
    pub clamp: bool,
    /// Unité scalaire.
    pub trans: bool,
}
pub const OP3: u32 = 0x1000;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Group {
    pub ops: Vec<Alu>,
    pub lit: [u32; 4],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tex {
    pub op: u32,
    pub resource: u32,
    pub sampler: u32,
    pub src: u32,
    pub dst: u32,
    pub src_sel: [u32; 4],
    pub dst_sel: [u32; 4],
    /// Coordonnée non normalisée (par axe).
    pub raw: [bool; 4],
    /// Décalages en demi-texels.
    pub off: [i32; 3],
    /// Biais de LOD en seizièmes.
    pub bias: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vtx {
    pub op: u32,
    pub kind: u32,
    pub buffer: u32,
    pub src: u32,
    pub src_chan: u32,
    pub dst: u32,
    pub dst_sel: [u32; 4],
    pub format: u32,
    pub num: u32,
    pub signed: bool,
    pub const_fields: bool,
    pub offset: u32,
    pub endian: u32,
    pub no_stride: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Fetch {
    Tex(Tex),
    Vtx(Vtx),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Cf {
    Nop,
    Alu { groups: Vec<Group>, push: bool, pops: u32, kind: u32 },
    Fetch(Vec<Fetch>),
    /// type (0 pixel, 1 position, 2 paramètre), base, registre, sélection, nombre.
    Export { ty: u32, base: u32, gpr: u32, sel: [u32; 4], burst: u32 },
    /// Anneau ou flux : opération, base, registre, masque, index, type, nombre, taille d'élément.
    Mem { op: u32, base: u32, gpr: u32, mask: u32, index: u32, ty: u32, burst: u32, elem: u32 },
    LoopStart { count: bool, konst: u32 },
    LoopEnd,
    Break,
    Continue,
    Push,
    /// Saut : déjà couvert par les masques (les instructions sautées n'ont aucun fil actif).
    Jump,
    Else { pops: u32 },
    Pop { pops: u32 },
    CallFs,
    Call(u32),
    Return,
    Emit { cut: bool, emit: bool },
    Kill,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub cf: Vec<Cf>,
    /// Constantes lues : nombre par bloc, par banque.
    pub blocks: [u32; 16],
    /// Banques lues par indice relatif.
    pub rel_blocks: u32,
    pub cfile: bool,
    pub rel_gpr: bool,
    pub kill: bool,
    pub gprs: u32,
    pub unknown: Vec<String>,
    pub texs: Vec<Tex>,
}

/// Opérations réservées à l'unité scalaire (numéros R600/R700).
fn trans_only(op: u32) -> bool {
    matches!(op, 0x60..=0x79 | 0x100C..=0x100F)
}

pub fn decode(words: &[u32], alt: bool) -> Program {
    let _ = alt;
    let mut p = Program::default();
    let w = |i: usize| words.get(i).copied().unwrap_or(0);
    let mut i = 0;
    let mut max_call = 0;
    loop {
        if 2 * i + 1 >= words.len() || p.cf.len() > 4096 {
            break;
        }
        let (a, b) = (w(2 * i), w(2 * i + 1));
        let op = b >> 23 & 0x7F;
        let alu = b >> 26 & 15;
        let mut end = b >> 21 & 1 != 0;
        let pops = b & 7;
        if alu >= 8 {
            // Clause ALU : son bit 21 fait partie du compte.
            end = false;
            let k = [(a >> 22 & 15, a >> 30, b >> 2 & 0xFF), (a >> 26 & 15, b & 3, b >> 10 & 0xFF)];
            let groups = decode_alu(words, (a & 0x3F_FFFF) as usize, (b >> 18 & 0x7F) as usize + 1, k, &mut p);
            p.cf.push(Cf::Alu { groups, push: alu == 9, pops: match alu { 10 => 1, 11 => 2, _ => 0 }, kind: alu });
        } else {
            let c = match op {
                0 => Cf::Nop,
                1..=3 => {
                    let n = (b >> 10 & 7 | (b >> 19 & 1) << 3) as usize + 1;
                    Cf::Fetch(decode_fetch(words, a as usize, n, &mut p))
                }
                4 | 6 | 7 => Cf::LoopStart { count: op != 6, konst: b >> 3 & 31 },
                5 => Cf::LoopEnd,
                8 => Cf::Continue,
                9 => Cf::Break,
                0xA => Cf::Jump,
                0xB | 0xC => Cf::Push,
                0xD => Cf::Else { pops },
                0xE => Cf::Pop { pops },
                0xF => Cf::Pop { pops },
                0x12 => {
                    max_call = max_call.max(a);
                    Cf::Call(a)
                }
                0x13 => Cf::CallFs,
                0x14 => Cf::Return,
                0x15 => Cf::Emit { cut: false, emit: true },
                0x16 => Cf::Emit { cut: true, emit: true },
                0x17 => Cf::Emit { cut: true, emit: false },
                0x18 => Cf::Kill,
                0x27 | 0x28 => Cf::Export { ty: a >> 13 & 3, base: a & 0x1FFF, gpr: a >> 15 & 127, sel: [b & 7, b >> 3 & 7, b >> 6 & 7, b >> 9 & 7], burst: (b >> 17 & 15) + 1 },
                0x20..=0x26 => Cf::Mem { op, base: a & 0x1FFF, gpr: a >> 15 & 127, mask: b >> 12 & 15, index: a >> 23 & 127, ty: a >> 13 & 3, burst: (b >> 17 & 15) + 1, elem: a >> 30 },
                _ => {
                    p.unknown.push(format!("CF {op:x}"));
                    Cf::Nop
                }
            };
            p.cf.push(c);
        }
        i += 1;
        if end && i as u32 > max_call {
            // Les sous-programmes placés après la fin sont décodés aussi.
            break;
        }
        if max_call != 0 && i as u32 > max_call && matches!(p.cf.last(), Some(Cf::Return)) {
            break;
        }
    }
    // Registres utilisés.
    let mut top = 0;
    for c in &p.cf {
        match c {
            Cf::Alu { groups, .. } => {
                for o in groups.iter().flat_map(|g| &g.ops) {
                    top = top.max(o.dst + 1);
                    for s in &o.src {
                        if s.sel < 128 {
                            top = top.max(s.sel + 1);
                        }
                        if s.rel && s.sel < 128 {
                            p.rel_gpr = true;
                        }
                    }
                    p.rel_gpr |= o.dst_rel;
                    p.kill |= matches!(o.op, 0x2C..=0x2F | 0x40 | 0x41 | 0x46..=0x49);
                }
            }
            Cf::Fetch(v) => {
                for f in v {
                    let (a, b) = match f {
                        Fetch::Tex(t) => {
                            p.texs.push(*t);
                            (t.src, t.dst)
                        }
                        Fetch::Vtx(v) => (v.src, v.dst),
                    };
                    top = top.max(a + 1).max(b + 1);
                }
            }
            Cf::Export { gpr, burst, .. } | Cf::Mem { gpr, burst, .. } => top = top.max(gpr + burst),
            Cf::Kill => p.kill = true,
            _ => {}
        }
    }
    p.gprs = top.min(128);
    p
}

fn decode_alu(words: &[u32], at: usize, slots: usize, k: [(u32, u32, u32); 2], p: &mut Program) -> Vec<Group> {
    let w = |i: usize| words.get(i).copied().unwrap_or(0);
    let mut v = Vec::new();
    let (mut i, end) = (2 * at, 2 * (at + slots));
    while i < end {
        let mut g = Group::default();
        let mut used = [false; 4];
        let mut lits = 0;
        loop {
            let (a, b) = (w(i), w(i + 1));
            i += 2;
            let s = |v: u32| Src { sel: v & 0x1FF, rel: v >> 9 & 1 != 0, chan: v >> 10 & 3, neg: v >> 12 & 1 != 0, abs: false };
            let mut o = Alu { src: [s(a), s(a >> 13), Src::default()], index: a >> 26 & 7, pred: a >> 29 & 3, dst: b >> 21 & 127, dst_rel: b >> 28 & 1 != 0, chan: b >> 29 & 3, clamp: b >> 31 != 0, ..Default::default() };
            let three = b >> 15 & 7 != 0;
            if three {
                o.op = OP3 + (b >> 13 & 31);
                o.src[2] = s(b);
                o.write = true;
            } else {
                o.op = b >> 7 & 0x7FF;
                o.src[0].abs = b & 1 != 0;
                o.src[1].abs = b >> 1 & 1 != 0;
                o.update_exec = b >> 2 & 1 != 0;
                o.update_pred = b >> 3 & 1 != 0;
                o.write = b >> 4 & 1 != 0;
                o.omod = b >> 5 & 3;
            }
            o.trans = trans_only(o.op) || used[o.chan as usize] || g.ops.len() == 4;
            if !o.trans {
                used[o.chan as usize] = true;
            }
            let n = operands(o.op);
            for s in o.src.iter_mut().take(n) {
                // Constantes : le cache devient (banque, indice) ; le fichier garde son indice.
                match s.sel {
                    128..=191 => {
                        let (bank, mode, addr) = k[(s.sel as usize - 128) / 32];
                        let idx = addr * 16 + (s.sel - 128) % 32;
                        let _ = mode;
                        s.sel = 0x1_0000 | bank << 12 | idx & 0xFFF;
                        p.blocks[bank as usize] = p.blocks[bank as usize].max((idx & 0xFFF) + 1);
                    }
                    253 => lits = lits.max(s.chan + 1),
                    256..=511 => p.cfile = true,
                    _ => {}
                }
            }
            for s in o.src.iter().take(n) {
                if s.rel && s.sel >= 0x1_0000 {
                    p.rel_blocks |= 1 << (s.sel >> 12 & 15);
                }
            }
            for s in o.src.iter_mut().skip(n) {
                *s = Src { sel: 248, ..Src::default() };
            }
            let last = a >> 31 != 0;
            g.ops.push(o);
            if last || i >= end || g.ops.len() == 5 {
                break;
            }
        }
        for c in 0..lits as usize {
            g.lit[c] = w(i + c);
        }
        i += 2 * lits.div_ceil(2) as usize;
        v.push(g);
    }
    v
}

/// Nombre d'opérandes.
pub fn operands(op: u32) -> usize {
    match op {
        OP3.. => 3,
        0x1A | 0x26 => 0,
        0x10..=0x14 | 0x15 | 0x16 | 0x18 | 0x19 | 0x24 | 0x27 | 0x33 | 0x53 | 0x60..=0x6F | 0x77..=0x79 => 1,
        _ => 2,
    }
}

fn decode_fetch(words: &[u32], at: usize, n: usize, p: &mut Program) -> Vec<Fetch> {
    let w = |i: usize| words.get(i).copied().unwrap_or(0);
    let sel = |b: u32| [b >> 9 & 7, b >> 12 & 7, b >> 15 & 7, b >> 18 & 7];
    (0..n)
        .map(|k| {
            let i = 2 * at + 4 * k;
            let (a, b, c) = (w(i), w(i + 1), w(i + 2));
            let op = a & 31;
            if op < 3 {
                if op == 2 {
                    p.unknown.push("VTX MEM".into());
                }
                let sem = op == 1;
                return Fetch::Vtx(Vtx { op, kind: a >> 5 & 3, buffer: a >> 8 & 0xFF, src: a >> 16 & 127, src_chan: a >> 24 & 3, dst: if sem { b & 0xFF } else { b & 127 }, dst_sel: sel(b), format: b >> 22 & 63, num: b >> 28 & 3, signed: b >> 30 & 1 != 0, const_fields: b >> 21 & 1 != 0, offset: c & 0xFFFF, endian: c >> 16 & 3, no_stride: c >> 18 & 1 != 0 });
            }
            let s5 = |v: u32| ((v & 31) as i32) << 27 >> 27;
            Fetch::Tex(Tex {
                op,
                resource: a >> 8 & 0xFF,
                sampler: c >> 15 & 31,
                src: a >> 16 & 127,
                dst: b & 127,
                src_sel: [c >> 20 & 7, c >> 23 & 7, c >> 26 & 7, c >> 29],
                dst_sel: sel(b),
                raw: [b >> 28 & 1 == 0, b >> 29 & 1 == 0, b >> 30 & 1 == 0, b >> 31 == 0],
                off: [s5(c), s5(c >> 5), s5(c >> 10)],
                bias: ((b >> 21 & 0x7F) as i32) << 25 >> 25,
            })
        })
        .collect()
}
