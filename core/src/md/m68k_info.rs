//! Tables du 68000 tirées du manuel : instructions valides, privilégiées, durées. Utilisées en mode `exact`
//! (bornes d'arcade) par l'interpréteur de référence et le recompilateur.

/// Modes d'adressage permis (bit n : mode n ; bits 7 à 11 : abs.W, abs.L, d16(PC), d8(PC,Xn), #imm).
const ALL: u16 = 0xFFF;
const DATA: u16 = 0xFFD;
const CONTROL: u16 = 0x7E4;
const DATA_ALT: u16 = 0x1FD;
const MEM_ALT: u16 = 0x1FC;

fn ea_ok(op: u16, set: u16) -> bool {
    let (mode, reg) = ((op >> 3) & 7, op & 7);
    let i = if mode < 7 { mode } else { 7 + reg };
    i < 12 && set & (1 << i) != 0
}

fn dst_ok(op: u16, set: u16) -> bool {
    ea_ok(((op >> 3) & 0x38) | ((op >> 9) & 7), set)
}

/// Instruction définie sur le 68000 (faux : exception 4 ; lignes A et F à part).
pub fn valid(op: u16) -> bool {
    let mode = (op >> 3) & 7;
    let size = (op >> 6) & 3;
    let opmode = (op >> 6) & 7;
    match op >> 12 {
        0 => {
            if op & 0x100 != 0 {
                return mode == 1 || ea_ok(op, if size == 0 { DATA } else { DATA_ALT });
            }
            match (op >> 9) & 7 {
                4 => ea_ok(op, if size == 0 { DATA & !0x800 } else { DATA_ALT }),
                7 => false,
                k => size != 3 && (ea_ok(op, DATA_ALT) || (op & 0x3F == 0x3C && size < 2 && matches!(k, 0 | 1 | 5))),
            }
        }
        1 => ea_ok(op, DATA) && dst_ok(op, DATA_ALT),
        2 | 3 => ea_ok(op, ALL) && dst_ok(op, 0x1FF),
        4 => {
            if op & 0x1C0 == 0x1C0 {
                return ea_ok(op, CONTROL);
            }
            if op & 0x100 != 0 {
                return op & 0x1C0 == 0x180 && ea_ok(op, DATA);
            }
            match op & 0xFC0 {
                0x2C0 => false,
                0x4C0 | 0x6C0 => ea_ok(op, DATA),
                0x840 => mode == 0 || ea_ok(op, CONTROL),
                0x880 | 0x8C0 => mode == 0 || ea_ok(op, 0x1E4 | 0x10),
                0xC80 | 0xCC0 => ea_ok(op, CONTROL | 0x08),
                0xC00 | 0xC40 | 0xE00 => false,
                0xE40 => match op & 0x3F {
                    0..=0x2F => true,
                    0x34 => false,
                    n => n <= 0x37,
                },
                0xE80 | 0xEC0 => ea_ok(op, CONTROL),
                _ => ea_ok(op, DATA_ALT),
            }
        }
        5 => match (size, mode) {
            (3, 1) => true,
            (3, _) | (0, _) => ea_ok(op, DATA_ALT),
            _ => ea_ok(op, 0x1FF),
        },
        6 => true,
        7 => op & 0x100 == 0,
        0x8 | 0xC => match opmode {
            3 | 7 => ea_ok(op, DATA),
            4 if mode < 2 => true,
            5 if mode < 2 => op >> 12 == 0xC,
            6 if mode < 2 => op >> 12 == 0xC && mode == 1,
            0..=2 => ea_ok(op, DATA),
            _ => ea_ok(op, MEM_ALT),
        },
        0x9 | 0xD | 0xB => match opmode {
            3 | 7 => ea_ok(op, ALL),
            0 => ea_ok(op, DATA),
            1 | 2 => ea_ok(op, ALL),
            _ if op >> 12 == 0xB => mode == 1 || ea_ok(op, DATA_ALT),
            _ => mode < 2 || ea_ok(op, MEM_ALT),
        },
        0xE => size != 3 || (op & 0x800 == 0 && ea_ok(op, MEM_ALT)),
        _ => false,
    }
}

pub fn privileged(op: u16) -> bool {
    matches!(op, 0x4E70 | 0x4E72 | 0x4E73 | 0x007C | 0x027C | 0x0A7C) || op & 0xFFC0 == 0x46C0 || op & 0xFFF0 == 0x4E60
}

/// Durée de l'opérande source (octet ou mot, long).
fn ea_time(op: u16, long: bool) -> u32 {
    const T: [u32; 12] = [0, 0, 4, 4, 6, 8, 10, 8, 12, 8, 10, 4];
    let (mode, reg) = ((op >> 3) & 7, op & 7);
    let i = if mode < 7 { mode } else { 7 + reg } as usize;
    let t = T.get(i).copied().unwrap_or(0);
    t + if long && i >= 2 { 4 } else { 0 }
}

/// Cycles fixes d'une instruction valide (parties variables ajoutées à l'exécution : décalages,
/// multiplications, divisions, branchements pris, MOVEM…).
pub fn cycles(op: u16) -> u32 {
    let mode = (op >> 3) & 7;
    let size = (op >> 6) & 3;
    let opmode = (op >> 6) & 7;
    let dn = mode == 0;
    let reg_or_imm = mode < 2 || op & 0x3F == 0x3C;
    let ctl = |t: [u32; 7]| {
        t[match mode {
            2..=4 => 0,
            5 => 1,
            6 => 2,
            _ => 3 + (op & 7) as usize % 4,
        }]
    };
    match op >> 12 {
        0 => {
            if op & 0x100 != 0 && mode == 1 {
                return if op & 0x40 != 0 { 24 } else { 16 };
            }
            let dynamic = op & 0x100 != 0;
            if dynamic || (op >> 9) & 7 == 4 {
                let t = match (size, dn) {
                    (0 | 1 | 3, true) => 6,
                    (_, true) => 8,
                    (0, false) => 4 + ea_time(op, false),
                    (_, false) => 8 + ea_time(op, false),
                };
                // BTST Dn,#imm : deux cycles de plus.
                return t + if dynamic { 0 } else { 4 } + if dynamic && op & 0x3F == 0x3C { 2 } else { 0 };
            }
            if op & 0x3F == 0x3C {
                return 20;
            }
            match ((op >> 9) & 7, dn, size == 2) {
                (6, true, true) => 14,
                (6, true, false) => 8,
                (6, false, true) => 12 + ea_time(op, true),
                (6, false, false) => 8 + ea_time(op, false),
                (_, true, true) => 16,
                (_, true, false) => 8,
                (_, false, true) => 20 + ea_time(op, true),
                (_, false, false) => 12 + ea_time(op, false),
            }
        }
        1..=3 => {
            let long = op >> 12 == 2;
            const D: [u32; 9] = [0, 0, 4, 4, 4, 8, 10, 8, 12];
            let dm = (op >> 6) & 7;
            let i = if dm < 7 { dm } else { 7 + ((op >> 9) & 7) } as usize;
            4 + ea_time(op, long) + D.get(i).copied().unwrap_or(0) + if long && i >= 2 { 4 } else { 0 }
        }
        4 => {
            if op & 0x1C0 == 0x1C0 {
                return ctl([4, 8, 12, 8, 12, 8, 12]);
            }
            if op & 0x1C0 == 0x180 {
                return 10 + ea_time(op, false);
            }
            match op & 0xFC0 {
                0x0C0 | 0x800 => if dn { 6 } else { 8 + ea_time(op, false) },
                0x4C0 | 0x6C0 => 12 + ea_time(op, false),
                0x840 => if dn { 4 } else { ctl([12, 16, 20, 16, 20, 16, 20]) },
                0x880 | 0x8C0 => if dn { 4 } else { ctl([8, 12, 14, 12, 16, 12, 14]) },
                0xC80 | 0xCC0 => ctl([12, 16, 18, 16, 20, 16, 18]),
                0xAC0 => if dn { 4 } else { 10 + ea_time(op, false) },
                0xA00 | 0xA40 | 0xA80 => 4 + ea_time(op, size == 2),
                0xE40 => match op & 0x3F {
                    0..=0x0F => 34,
                    0x10..=0x17 => 16,
                    0x18..=0x1F => 12,
                    0x30 => 132,
                    0x33 | 0x37 => 20,
                    0x35 => 16,
                    _ => 4,
                },
                0xE80 => ctl([16, 18, 22, 18, 20, 18, 22]),
                0xEC0 => ctl([8, 10, 14, 10, 12, 10, 14]),
                _ => match (dn, size == 2) {
                    (true, false) => 4,
                    (true, true) => 6,
                    (false, false) => 8 + ea_time(op, false),
                    (false, true) => 12 + ea_time(op, true),
                },
            }
        }
        5 => {
            if size == 3 {
                return if mode == 1 { 10 } else if dn { 4 } else { 8 + ea_time(op, false) };
            }
            match (mode, size == 2) {
                (0, false) => 4,
                (0, true) | (1, _) => 8,
                (_, false) => 8 + ea_time(op, false),
                (_, true) => 12 + ea_time(op, true),
            }
        }
        6 => if op >> 8 == 0x61 { 18 } else { 10 },
        7 => 4,
        0x8 | 0xC if opmode == 3 || opmode == 7 => ea_time(op, false) + if op >> 12 == 8 { 0 } else { 38 },
        0x8 | 0xC if opmode == 4 && mode < 2 => if dn { 6 } else { 18 },
        0xC if opmode >= 5 && mode < 2 => 6,
        0x8 | 0xC | 0x9 | 0xD => match opmode {
            0 | 1 => 4 + ea_time(op, false),
            2 | 7 => ea_time(op, true) + if reg_or_imm { 8 } else { 6 },
            3 => 8 + ea_time(op, false),
            _ if dn => if opmode == 6 { 8 } else { 4 },
            _ if mode == 1 => if opmode == 6 { 30 } else { 18 },
            6 => 12 + ea_time(op, true),
            _ => 8 + ea_time(op, false),
        },
        0xB => match opmode {
            0 | 1 => 4 + ea_time(op, false),
            2 | 7 => 6 + ea_time(op, true),
            3 => 6 + ea_time(op, false),
            _ if dn => if opmode == 6 { 8 } else { 4 },
            _ if mode == 1 => if opmode == 6 { 20 } else { 12 },
            6 => 12 + ea_time(op, true),
            _ => 8 + ea_time(op, false),
        },
        0xE => if size == 3 { 8 + ea_time(op, false) } else if size == 2 { 8 } else { 6 },
        _ => 34,
    }
}

/// Cycles internes d'une division (diviseur non nul), d'après le microcode.
pub fn div_cycles(d: u32, s: u32, signed: bool) -> u32 {
    if signed {
        let (ad, abs) = ((d as i32).unsigned_abs(), (s as u16 as i16 as i32).unsigned_abs());
        let (neg_d, neg_s) = ((d as i32) < 0, (s as i16) < 0);
        let base: i32 = if neg_d { 7 } else { 6 };
        if ad >> 16 >= abs {
            return (base as u32 + 2) * 2;
        }
        let q = ad / abs;
        let zeros = 15 - ((q >> 1) & 0x7FFF).count_ones() as i32;
        let adj = match (neg_s, neg_d) {
            (true, _) => 0,
            (false, true) => 1,
            (false, false) => -1,
        };
        ((base + 55 + adj + zeros) * 2) as u32
    } else {
        if d >> 16 >= s {
            return 10;
        }
        let hdiv = s << 16;
        let mut r = d;
        let mut t = 38;
        for _ in 0..15 {
            let carry = r & 0x8000_0000 != 0;
            r <<= 1;
            if carry {
                r = r.wrapping_sub(hdiv);
            } else {
                t += 2;
                if r >= hdiv {
                    r -= hdiv;
                    t -= 1;
                }
            }
        }
        t * 2
    }
}

/// Cycles internes d'une multiplication : 2 par 1 (MULU) ou par changement de bit (MULS) du multiplicateur.
pub fn mul_cycles(s: u32, signed: bool) -> u32 {
    let s = s & 0xFFFF;
    2 * if signed { (s ^ (s << 1)) & 0xFFFF } else { s }.count_ones()
}
