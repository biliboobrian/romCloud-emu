//! Décodage des instructions du SM83 (processeur du Game Boy) : longueur, durée et nature, partagés par
//! l'interpréteur et le recompilateur (fin des blocs, cibles des sauts).

/// Nature d'une instruction pour le découpage en blocs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Exécution qui continue à l'instruction suivante.
    Normal,
    /// JP a16 (condition éventuelle) : cible absolue.
    Jump { cond: bool },
    /// JR e8 (condition éventuelle).
    JumpRel { cond: bool },
    /// CALL a16 (condition éventuelle).
    Call { cond: bool },
    /// RET (condition éventuelle).
    Ret { cond: bool },
    Reti,
    /// RST : appel de l'adresse fixe.
    Rst(u16),
    /// JP HL : cible calculée.
    JumpHl,
    Halt,
    Stop,
    Ei,
    Di,
    /// Codes sans instruction (le processeur se bloque).
    Illegal,
}

/// Longueur en octets (préfixe CB compris).
pub fn len(op: u8) -> u16 {
    match op {
        0xCB => 2,
        0x01 | 0x11 | 0x21 | 0x31 | 0x08 | 0xC2 | 0xC3 | 0xC4 | 0xCA | 0xCC | 0xCD | 0xD2 | 0xD4 | 0xDA | 0xDC | 0xEA | 0xFA => 3,
        0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E | 0x10 | 0x18 | 0x20 | 0x28 | 0x30 | 0x38 | 0xC6 | 0xCE | 0xD6
        | 0xDE | 0xE0 | 0xE6 | 0xE8 | 0xEE | 0xF0 | 0xF6 | 0xF8 | 0xFE => 2,
        _ => 1,
    }
}

/// Durée en cycles d'horloge (4,19 MHz) : (branche non prise, branche prise).
pub fn cycles(op: u8, cb: u8) -> (u32, u32) {
    match op {
        0xCB => {
            let hl = cb & 7 == 6;
            let c = match (cb >> 6, hl) {
                (1, true) => 12, // BIT n,(HL)
                (_, true) => 16,
                _ => 8,
            };
            (c, c)
        }
        0x20 | 0x28 | 0x30 | 0x38 => (8, 12),
        0xC2 | 0xCA | 0xD2 | 0xDA => (12, 16),
        0xC4 | 0xCC | 0xD4 | 0xDC => (12, 24),
        0xC0 | 0xC8 | 0xD0 | 0xD8 => (8, 20),
        _ => {
            let c = BASE[op as usize] as u32;
            (c, c)
        }
    }
}

/// Durée des instructions sans condition.
const BASE: [u8; 256] = [
    // 0x00
    4, 12, 8, 8, 4, 4, 8, 4, 20, 8, 8, 8, 4, 4, 8, 4, //
    // 0x10
    4, 12, 8, 8, 4, 4, 8, 4, 12, 8, 8, 8, 4, 4, 8, 4, //
    // 0x20
    8, 12, 8, 8, 4, 4, 8, 4, 8, 8, 8, 8, 4, 4, 8, 4, //
    // 0x30
    8, 12, 8, 8, 12, 12, 12, 4, 8, 8, 8, 8, 4, 4, 8, 4, //
    // 0x40 – 0x7F : LD r,r' (8 avec (HL)), HALT
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, //
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, //
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, //
    8, 8, 8, 8, 8, 8, 4, 8, 4, 4, 4, 4, 4, 4, 8, 4, //
    // 0x80 – 0xBF : opérations sur A
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, //
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, //
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, //
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, //
    // 0xC0
    8, 12, 12, 16, 12, 16, 8, 16, 8, 16, 12, 4, 12, 24, 8, 16, //
    // 0xD0
    8, 12, 12, 4, 12, 16, 8, 16, 8, 16, 12, 4, 12, 4, 8, 16, //
    // 0xE0
    12, 12, 8, 4, 4, 16, 8, 16, 16, 4, 16, 4, 4, 4, 8, 16, //
    // 0xF0
    12, 12, 8, 4, 4, 16, 8, 16, 12, 8, 16, 4, 4, 4, 8, 16, //
];

pub fn kind(op: u8) -> Kind {
    match op {
        0xC3 => Kind::Jump { cond: false },
        0xC2 | 0xCA | 0xD2 | 0xDA => Kind::Jump { cond: true },
        0x18 => Kind::JumpRel { cond: false },
        0x20 | 0x28 | 0x30 | 0x38 => Kind::JumpRel { cond: true },
        0xCD => Kind::Call { cond: false },
        0xC4 | 0xCC | 0xD4 | 0xDC => Kind::Call { cond: true },
        0xC9 => Kind::Ret { cond: false },
        0xC0 | 0xC8 | 0xD0 | 0xD8 => Kind::Ret { cond: true },
        0xD9 => Kind::Reti,
        0xC7 | 0xCF | 0xD7 | 0xDF | 0xE7 | 0xEF | 0xF7 | 0xFF => Kind::Rst((op & 0x38) as u16),
        0xE9 => Kind::JumpHl,
        0x76 => Kind::Halt,
        0x10 => Kind::Stop,
        0xFB => Kind::Ei,
        0xF3 => Kind::Di,
        0xD3 | 0xDB | 0xDD | 0xE3 | 0xE4 | 0xEB | 0xEC | 0xED | 0xF4 | 0xFC | 0xFD => Kind::Illegal,
        _ => Kind::Normal,
    }
}

/// Condition des sauts, appels et retours conditionnels (bits 3-4) : NZ, Z, NC, C.
pub fn cond_index(op: u8) -> u8 {
    (op >> 3) & 3
}
