//! BIOS simulé, d'après la documentation publique : image de 64 Ko faite de nos propres octets (vecteurs,
//! relais vers les routines du jeu, table des appels), appels système en Rust, et état laissé au jeu au
//! démarrage. Police : font8x8 de Daniel Hepper (domaine public), codes 20H à 7EH ; pas de katakana.
use super::bus::{Bus, INT0};
use super::sem::{State, IFF, INTNEST, RFP, XSP};

/// Instruction réservée au BIOS simulé (code indéfini sur le processeur), suivie du numéro.
const HLE: u8 = 0x1F;
const N_SWI: u8 = 0x01;
const N_VBLANK: u8 = 0x02;
const N_OFF: u8 = 0x03;
const N_INT0: u8 = 0x04;
/// Entrées de la table FFFE00 : `N_CALL + n`.
const N_CALL: u8 = 0x40;

/// Adresse d'une routine qui ne fait que RETI (vecteurs du jeu par défaut).
const RETI: u32 = 0xFF_1000;

/// (vecteur du processeur, case de la table du jeu en 6FB8).
const USER: [(u32, u32); 18] = [
    (0x0C, 0x6FB8), // SWI 3 à 6
    (0x10, 0x6FBC),
    (0x14, 0x6FC0),
    (0x18, 0x6FC4),
    (0x28, 0x6FC8), // alarme
    (0x2C, 0x6FCC), // trame
    (0x30, 0x6FD0), // Z80
    (0x40, 0x6FD4), // temporisateurs
    (0x44, 0x6FD8),
    (0x48, 0x6FDC),
    (0x4C, 0x6FE0),
    (0x60, 0x6FE4), // liaison série
    (0x64, 0x6FE8),
    (0x74, 0x6FF0), // fins de micro-DMA
    (0x78, 0x6FF4),
    (0x7C, 0x6FF8),
    (0x80, 0x6FFC),
    (0x70, 0x6FEC), // convertisseur : réservé
];

/// Image du BIOS simulé.
pub fn image() -> Vec<u8> {
    let mut b = vec![0xFFu8; 0x1_0000];
    let mut at = 0x1000;
    let mut put = |b: &mut Vec<u8>, bytes: &[u8]| -> u32 {
        let a = at;
        b[a..a + bytes.len()].copy_from_slice(bytes);
        at += bytes.len();
        0xFF_0000 + a as u32
    };
    let vec = |b: &mut Vec<u8>, off: u32, to: u32| b[0xFF00 + off as usize..][..4].copy_from_slice(&to.to_le_bytes());
    let reti = put(&mut b, &[0x07]);
    debug_assert_eq!(reti, RETI);
    // Arrêt de la console : HALT en boucle, interruptions coupées.
    let off = put(&mut b, &[HLE, N_OFF, 0x06, 0x07, 0x05, 0x68, 0xFB]);
    for v in (0..0x84).step_by(4) {
        vec(&mut b, v, reti);
    }
    for v in [0x00, 0x08, 0x1C, 0x20, 0x24] {
        vec(&mut b, v, off);
    }
    for (v, user) in USER {
        let [l, h] = (user as u16).to_le_bytes();
        let [l2, h2] = (user as u16 + 2).to_le_bytes();
        let mut code = match v {
            0x2C => vec![HLE, N_VBLANK],
            0x28 => vec![HLE, N_INT0],
            _ => vec![],
        };
        // PUSHW (user+2) ; PUSHW (user) ; RET : saut à la routine du jeu, registres intacts.
        code.extend([0xD1, l2, h2, 0x04, 0xD1, l, h, 0x04, 0x0E]);
        let a = put(&mut b, &code);
        vec(&mut b, v, a);
    }
    // SWI 1 : numéro d'appel dans RW3.
    let swi = put(&mut b, &[HLE, N_SWI, 0x07]);
    vec(&mut b, 0x04, swi);
    for n in 0..0x40u8 {
        let a = put(&mut b, &[HLE, N_CALL + n, 0x0E]);
        b[0xFE00 + 4 * n as usize..][..4].copy_from_slice(&a.to_le_bytes());
    }
    b
}

/// Traitement d'une instruction réservée.
pub fn call(bus: &mut Bus, st: &mut State, n: u32) {
    match n as u8 {
        N_SWI => {
            let rw3 = st.r[12] >> 8 & 0xFF;
            system(bus, st, rw3);
        }
        N_VBLANK => vblank(bus),
        N_INT0 => {}
        N_OFF => bus.off = true,
        n if n >= N_CALL => system(bus, st, (n - N_CALL) as u32),
        _ => {}
    }
}

/// Début de la routine de trame : manette, pile, demande d'extinction.
fn vblank(bus: &mut Bus) {
    bus.ram[0x6F82] = bus.buttons as u8 & 0x7F;
    bus.ram[0x6F80..0x6F82].copy_from_slice(&0x3FFu16.to_le_bytes());
    if bus.power {
        bus.ram[0x6F85] |= 0x80;
    }
}

const OK: u32 = 0;
const ERROR: u32 = 0xFF;

/// Appels système ; paramètres et résultat dans le banc 3.
pub fn system(bus: &mut Bus, st: &mut State, n: u32) {
    let (wa, bc, de, hl) = (st.r[12], st.r[13], st.r[14], st.r[15]);
    let (a, b, c) = (wa & 0xFF, bc >> 8 & 0xFF, bc & 0xFF);
    let set_a = |st: &mut State, v: u32| st.r[12] = st.r[12] & !0xFF | v;
    match n {
        // VECT_SHUTDOWN
        0x00 => {
            bus.off = true;
            st.r[IFF] = 7;
            st.halted = 1;
        }
        // VECT_CLOCKGEARSET : 6,144 MHz divisé par 2 puissance RB3.
        0x01 => {
            bus.set_byte(0x80, b.min(4) as u8);
            bus.ram[0x6F83] = c as u8;
        }
        // VECT_RTCGET : sept octets BCD en XHL3.
        0x02 => {
            let t: [u8; 7] = std::array::from_fn(|i| match i {
                6 => bus.byte(0x97),
                i => bus.io[0x91 + i],
            });
            if hl & 0xFF_FFFF < 0xC000 {
                for (i, v) in t.into_iter().enumerate() {
                    bus.set_byte((hl + i as u32) & 0xFF_FFFF, v);
                }
            }
        }
        // VECT_INTLVSET : source RC3 (0 à 9), niveau RB3.
        0x04 => {
            let regs = [(0x70, 0), (0x71, 4), (0x73, 0), (0x73, 4), (0x74, 0), (0x74, 4), (0x79, 0), (0x79, 4), (0x7A, 0), (0x7A, 4)];
            if let Some(&(r, s)) = regs.get(c as usize) {
                // Bit de demande écrit à 1 : laissé tel quel ; l'autre quartet aussi.
                let v = bus.io[r] & (0x70 >> s) | 0x88 | (b.min(5) as u8) << s;
                bus.set_byte(r as u32, v);
            }
        }
        // VECT_SYSFONTSET : couleurs des points allumés (RA3 bits 0-1) et éteints (bits 4-5).
        0x05 => {
            let (on, off) = (a & 3, a >> 4 & 3);
            for code in 0..256u32 {
                let glyph = glyph(code);
                for (y, bits) in glyph.into_iter().enumerate() {
                    let w = (0..8).fold(0u32, |w, x| w << 2 | if bits >> x & 1 != 0 { on } else { off });
                    let at = 0xA000 + code * 16 + 2 * y as u32;
                    bus.set_byte(at, w as u8);
                    bus.set_byte(at + 1, (w >> 8) as u8);
                }
            }
        }
        // VECT_FLASHWRITE : RBC3 pages de 256 octets de XHL3 vers la position XDE3 de la carte RA3.
        0x06 => {
            let card = (a & 1) as usize;
            let mut ok = bus.chips[card].present();
            let count = (bc & 0xFFFF) * 256;
            for i in 0..count {
                let v = bus.byte((hl + i) & 0xFF_FFFF);
                let at = (de + i) as usize & 0x1F_FFFF;
                if !ok {
                    break;
                }
                bus.chips[card].program(at, v);
                // Un bit à 0 ne remonte pas : erreur, comme la vérification du BIOS.
                ok = bus.chips[card].data[at] == v;
            }
            cart_touched(bus);
            set_a(st, if ok { OK } else { ERROR });
        }
        // VECT_FLASHALLERS : tous les blocs, sauf le dernier (réservé au système).
        0x07 => {
            let card = (a & 1) as usize;
            for k in 0..bus.chips[card].block_count().saturating_sub(1) {
                bus.chips[card].erase(k);
            }
            cart_touched(bus);
            set_a(st, if bus.chips[card].present() { OK } else { ERROR });
        }
        // VECT_FLASHERS : bloc RB3.
        0x08 => {
            let card = (a & 1) as usize;
            let ok = (b as usize) < bus.chips[card].block_count();
            bus.chips[card].erase(b as usize);
            cart_touched(bus);
            set_a(st, if ok { OK } else { ERROR });
        }
        // VECT_ALARMSET : QC3 jour, RB3 heure, RC3 minute (BCD).
        0x09 => {
            bus.alarm = Some([(bc >> 16) as u8, b as u8, c as u8]);
            set_a(st, OK);
        }
        // VECT_ALARMDOWNSET : réveil de la console éteinte, sans effet ici.
        0x0B => set_a(st, OK),
        // VECT_FLASHPROTECT : RB3 premier bloc, RD3 nombre.
        0x0D => {
            let card = (a & 1) as usize;
            for k in 0..(de >> 8 & 0xFF) {
                bus.chips[card].protect((b + k) as usize);
            }
            set_a(st, OK);
        }
        // VECT_GEMODESET : RA3 à 10H ou plus, couleur ; sinon compatible monochrome.
        0x0E => ge_mode(bus, a >= 0x10),
        // Liaison série : aucune console en face.
        0x10 => set_a(st, OK),
        0x13 => set_a(st, OK),
        0x14 => set_a(st, 1),
        0x15 => bus.set_byte(0xB2, 0),
        0x16 => bus.set_byte(0xB2, 1),
        0x17 | 0x18 => st.r[12] &= !0xFFFF,
        0x19 => {
            st.r[13] &= !0xFF00;
            set_a(st, OK);
        }
        0x1A => set_a(st, 1),
        _ => {}
    }
}

fn cart_touched(bus: &mut Bus) {
    bus.cart_changed = true;
    bus.saved = false;
    *super::cpu::Board::sync_flag(bus) = true;
}

fn ge_mode(bus: &mut Bus, color: bool) {
    bus.video.mem[0x7E2] = if color { 0 } else { 0x80 };
    bus.ram[0x6F95] = if color { 0x10 } else { 0 };
}

/// État laissé au jeu : registres, zone système, interruptions, vidéo.
pub fn hand_off(bus: &mut Bus, st: &mut State, entry: u32, color: bool) {
    let r = &mut st.r;
    r.fill(0);
    r[XSP] = 0x6C00;
    // Relevés sur la console ; XIX, XIY et XIZ y pointent dans le BIOS et la zone système.
    r[0] = 0xDD;
    r[1] = 0x20_0018;
    r[16] = 0xFF_23C3;
    r[17] = 0xFF_23DF;
    r[18] = 0x6480;
    r[IFF] = 7;
    r[RFP] = 0;
    r[INTNEST] = 0;
    st.pc = entry & 0xFF_FFFF;
    st.halted = 0;

    let default = if bus.hle { RETI } else { 0xFF_23DF };
    for (_, user) in USER {
        bus.ram[user as usize..][..4].copy_from_slice(&default.to_le_bytes());
    }
    bus.ram[0x6C58] = bus.chips[0].size_code();
    bus.ram[0x6C59] = bus.chips[1].size_code();
    // Jeu lancé : adresse de départ, numéro, version, titre ; console déjà réglée.
    let head: [u8; 0x14] = bus.chips[0].data[0x1C..0x30].try_into().unwrap();
    bus.ram[0x6C00..0x6C07].copy_from_slice(&head[..7]);
    bus.ram[0x6C08..0x6C14].copy_from_slice(&head[8..]);
    bus.ram[0x6E82..0x6E84].copy_from_slice(&head[4..6]);
    bus.ram[0x6C55] = 1;
    bus.ram[0x6C7A..0x6C7E].copy_from_slice(&[0xA5, 0xA5, 0xA5, 0x5A]);
    bus.ram[0x6F80..0x6F82].copy_from_slice(&0x3FFu16.to_le_bytes());
    bus.ram[0x6F83] = 0x40;
    // User_Boot : démarrage normal ; User_Shutdown, User_Answer ; langue : anglais ; console couleur.
    bus.ram[0x6F84] = 0x40;
    bus.ram[0x6F85] = 0;
    bus.ram[0x6F86] = 0;
    bus.ram[0x6F87] = 1;
    bus.ram[0x6F91] = if bus.video.mono { 0 } else { 0x10 };

    // Registres tels que le BIOS les laisse : ports, temporisateurs, liaison série, zones mémoire, trame au
    // niveau 4, chien de garde armé.
    for (a, v) in [
        (0x09, 0xFF), (0x0D, 0x08), (0x10, 0x34), (0x11, 0x3C), (0x15, 0x3F), (0x18, 0x3F), (0x1A, 0x2D), (0x1B, 0x01),
        (0x1E, 0x03), (0x1F, 0xB2), (0x22, 0x01), (0x23, 0x90), (0x24, 0x03), (0x25, 0xFC), (0x26, 0x90), (0x27, 0x62),
        (0x28, 0x05), (0x2C, 0x0C), (0x2D, 0x0C), (0x2E, 0x4C), (0x2F, 0x4C), (0x38, 0x30), (0x3C, 0x20), (0x3D, 0xFF),
        (0x3E, 0x80), (0x3F, 0x7F), (0x48, 0x30), (0x51, 0x20), (0x52, 0x69), (0x53, 0x15), (0x5C, 0xFF), (0x5D, 0xFF),
        (0x5E, 0xFF), (0x5F, 0xFF), (0x68, 0x17), (0x69, 0x17), (0x6A, 0x03), (0x6B, 0x03), (0x6C, 0x02), (0x6E, 0xF0),
        (0x70, 0x02), (0x71, 0x54), (0x7B, 0x04), (0xB2, 0x01), (0xB3, 0x04), (0xB4, 0x0A), (0xB8, 0xAA), (0xB9, 0xAA),
    ] {
        bus.io[a] = v;
    }
    ge_mode(bus, color && !bus.video.mono);
    bus.ram[0x6F95] = 0;
    let mem = &mut bus.video.mem;
    mem[0] = 0xC0;
    // Fenêtre réduite à rien : le jeu l'ouvre quand son image est prête.
    (mem[2], mem[3], mem[4], mem[5]) = (0, 0, 0, 0);
    mem[0x118] = 0x80;
    // Mode compatible : rampe de gris, répétée pour chaque plan et chaque code de palette.
    let ramp = [0xFFFu16, 0xDDD, 0xBBB, 0x999, 0x777, 0x444, 0x333, 0x000];
    for i in 0..64 {
        mem[0x380 + 2 * i..0x382 + 2 * i].copy_from_slice(&ramp[i % 8].to_le_bytes());
    }
    let _ = INT0;
}

/// Dessin 8 x 8 d'un caractère : un octet par ligne, bit 0 à gauche.
fn glyph(code: u32) -> [u8; 8] {
    match code {
        0x20..=0x7E => std::array::from_fn(|y| FONT[(code as usize - 0x20) * 8 + y]),
        _ => [0; 8],
    }
}

include!("font.rs");
