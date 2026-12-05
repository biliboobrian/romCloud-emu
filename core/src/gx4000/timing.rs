//! Durées des instructions du Z80 sur un Amstrad, en microsecondes.
//!
//! Le circuit vidéo tient WAIT trois cycles sur quatre : chaque cycle machine qui accède au bus est retardé
//! jusqu'à ce que son deuxième temps (le troisième pour une entrée-sortie) tombe sur le cycle libre, et toute
//! instruction dure un nombre entier de microsecondes (4 cycles à 4 MHz). Les cycles sans accès ne sont pas
//! retardés. La table ci-dessous est le résultat de cette règle pour chaque instruction ; `m_cycles` (essais)
//! la recalcule à partir du découpage en cycles machine.

/// Durée de l'instruction dont les octets sont `b`, qui a pris `t` cycles exacts (ce qui distingue un saut
/// pris d'un saut non pris). `t` nul : la variante la plus courte.
pub fn nops(b: &[u8], t: u32) -> u32 {
    match b[0] {
        0xCB => cb(b[1]),
        0xED => ed(b[1], t),
        0xDD | 0xFD => match b[1] {
            // Préfixe sans effet : une microseconde, puis l'instruction qui suit.
            0xDD | 0xFD | 0xED if b.len() > 2 => 1 + nops(&b[1..], t.saturating_sub(4)),
            0xDD | 0xFD | 0xED => 2,
            0xCB => {
                if b.get(3).is_some_and(|op| op & 0xC0 == 0x40) {
                    6
                } else {
                    7
                }
            }
            0x34 | 0x35 | 0x36 => 6,
            op @ 0x40..=0xBF if op != 0x76 && (op & 7 == 6 || op & 0xF8 == 0x70) => 5,
            op => 1 + main(op, t.saturating_sub(4)),
        },
        op => main(op, t),
    }
}

/// Microseconde de l'instruction où ses accès aux ports et aux registres en mémoire prennent effet : la
/// dernière de la variante courte.
pub fn access(b: &[u8]) -> u32 {
    nops(b, 0) - 1
}

fn main(op: u8, t: u32) -> u32 {
    let y = (op >> 3) & 7;
    match op {
        0x76 => 1,
        0x40..=0x7F => 1 + (op & 7 == 6 || y == 6) as u32,
        0x80..=0xBF => 1 + (op & 7 == 6) as u32,
        0x00..=0x3F => match op & 7 {
            0 => match op {
                0x00 | 0x08 => 1,
                // DJNZ
                0x10 => 3 + (t == 13) as u32,
                0x18 => 3,
                _ => 2 + (t == 12) as u32,
            },
            // LD rr,nn ; ADD HL,rr
            1 => 3,
            2 => match op {
                0x22 | 0x2A => 5,
                0x32 | 0x3A => 4,
                _ => 2,
            },
            3 => 2,
            4 | 5 => 1 + 2 * (y == 6) as u32,
            6 => 2 + (y == 6) as u32,
            _ => 1,
        },
        _ => match op & 7 {
            // RET cc
            0 => 2 + 2 * (t == 11) as u32,
            1 => match op {
                0xC9 => 3,
                0xD9 | 0xE9 => 1,
                0xF9 => 2,
                _ => 3,
            },
            2 => 3,
            3 => match op {
                0xC3 | 0xD3 | 0xDB => 3,
                0xE3 => 6,
                _ => 1,
            },
            // CALL cc
            4 => 3 + 2 * (t == 17) as u32,
            5 => 4 + (op == 0xCD) as u32,
            6 => 2,
            _ => 4,
        },
    }
}

fn cb(op: u8) -> u32 {
    if op & 7 != 6 {
        2
    } else if op & 0xC0 == 0x40 {
        3
    } else {
        4
    }
}

fn ed(op: u8, t: u32) -> u32 {
    let y = (op >> 3) & 7;
    match op {
        0x40..=0x7F => match op & 7 {
            0..=2 => 4,
            3 => 6,
            4 | 6 => 2,
            5 => 4,
            _ => match y {
                0..=3 => 3,
                4 | 5 => 5,
                _ => 2,
            },
        },
        0xA0..=0xBB if op & 7 <= 3 && y >= 4 => {
            if t == 21 {
                6
            } else {
                5 - (op & 7 == 1) as u32
            }
        }
        _ => 2,
    }
}

/// Essais : la même durée, recalculée par la règle du WAIT à partir du découpage de l'instruction en cycles
/// machine (`cycles` : nature et longueur de chacun).
#[cfg(test)]
pub mod m_cycles {
    #[derive(Clone, Copy, PartialEq)]
    pub enum M {
        /// Lecture ou écriture en mémoire (dont la lecture de l'instruction).
        Mem(u32),
        /// Entrée-sortie.
        Io(u32),
        /// Sans accès au bus.
        Idle(u32),
    }

    pub fn micros(cycles: &[M]) -> u32 {
        let mut t = 0;
        for &m in cycles {
            let (len, sampled) = match m {
                M::Mem(n) => (n, Some(1)),
                M::Io(n) => (n, Some(2)),
                M::Idle(n) => (n, None),
            };
            if let Some(s) = sampled {
                // WAIT est relâché pendant le cycle de phase 1 (la lecture de l'instruction part en phase 0).
                while (t + s) % 4 != 1 {
                    t += 1;
                }
            }
            t += len;
        }
        t.div_ceil(4)
    }
}
