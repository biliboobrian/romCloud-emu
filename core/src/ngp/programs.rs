//! Essais de la machine par de petits programmes assemblés ici, sur le BIOS simulé ; avec NGP_BIOS_DIR, les
//! mêmes appels sont refaits par le vrai BIOS et les résultats comparés.
use super::*;
use crate::system::Machine;

/// Cartouche de 64 Ko : en-tête, puis `code` en 200040H.
fn cart(code: &[u8], color: bool) -> Vec<u8> {
    let mut r = vec![0xFF; 0x1_0000];
    r[..0x1C].copy_from_slice(b" LICENSED BY SNK CORPORATION");
    r[0x1C..0x20].copy_from_slice(&0x20_0040u32.to_le_bytes());
    r[0x20..0x24].copy_from_slice(&[0x99, 0x99, 1, if color { 0x10 } else { 0 }]);
    r[0x24..0x30].copy_from_slice(b"ESSAI       ");
    r[0x30..0x40].fill(0);
    r[0x40..0x40 + code.len()].copy_from_slice(code);
    r
}
/// Suites d'instructions : registres du banc 3, SWI 1, rangement de RWA3 en 4F00H.
fn ld(reg: u8, v: u32, n: usize) -> Vec<u8> {
    let mut c = vec![[0xC7, 0xD7, 0, 0xE7][n - 1], reg, 0x03];
    c.extend(&v.to_le_bytes()[..n]);
    c
}
const RA3: u8 = 0x30;
const RW3: u8 = 0x31;
const RC3: u8 = 0x34;
const RB3: u8 = 0x35;
const RBC3: u8 = 0x34;
const XDE3: u8 = 0x38;
const XHL3: u8 = 0x3C;
fn syscall(n: u8) -> Vec<u8> {
    let mut c = ld(RW3, n as u32, 1);
    c.push(0xF9);
    c
}
/// LD (a),n
fn poke(a: u16, v: u8) -> Vec<u8> {
    let [l, h] = a.to_le_bytes();
    vec![0xF1, l, h, 0x00, v]
}
const EI0: [u8; 2] = [0x06, 0x00];
const FOREVER: [u8; 2] = [0x68, 0xFE];

fn run(code: &[u8], bios: Option<Vec<u8>>, frames: u32) -> Box<Ngp> {
    let mut m = Ngp::with(cart(code, true), bios, false, false, None).unwrap();
    for _ in 0..frames {
        m.run_frame(0);
    }
    m
}
fn real() -> Option<Vec<u8>> {
    std::env::var_os("NGP_BIOS_DIR").and_then(|_| find_bios(false))
}
/// Le programme sur le BIOS simulé, puis sur le vrai s'il est là.
fn both(code: &[u8], frames: u32, check: impl Fn(&Ngp, &str)) {
    check(&run(code, None, frames), "simulé");
    if let Some(b) = real() {
        check(&run(code, Some(b), frames), "vrai");
    }
}
fn ra3(m: &Ngp) -> u32 {
    m.core.st.r[12] & 0xFF
}

#[test]
fn bios_font() {
    for ra in [0x03u8, 0x01, 0x21, 0x12] {
        let code = [ld(RA3, ra as u32, 1), syscall(5), poke(0x4F00, 1), FOREVER.to_vec()].concat();
        both(&code, 30, |m, who| {
            assert_eq!(m.bus.ram[0x4F00], 1, "{who} : pas revenu, PC {:06X} {:02X?}", m.core.st.pc, &m.bus.io[0x70..0x7C]);
            let px = |c: usize| (0..64).map(|i| m.bus.video.mem[0x2000 + c * 16 + i / 4] >> (2 * (i % 4)) & 3).collect::<Vec<_>>();
            let (on, off) = (ra & 3, ra >> 4 & 3);
            for c in 0x21..0x7F {
                let p = px(c);
                assert!(p.contains(&on), "{who} : caractère {c:02X} vide");
                assert!(p.iter().all(|&v| v == on || v == off), "{who} : couleurs du caractère {c:02X} {p:?}");
            }
            assert!(px(0x20).iter().all(|&v| v == off), "{who}");
            // Le I est symétrique et le L tient à gauche : sens des points.
            let l = px(b'L' as usize);
            let left = (0..8).filter(|&y| (0..4).any(|x| l[y * 8 + 4 + x] == on || l[y * 8 + x] == on)).count();
            assert!(left >= 5, "{who}");
        });
    }
}

#[test]
fn bios_interrupt_levels() {
    for src in 0..10u32 {
        for level in [0u32, 1, 3, 5, 6] {
            let code = [poke(0x73, 0x00), ld(RC3, src, 1), ld(RB3, level, 1), syscall(4), FOREVER.to_vec()].concat();
            let reg = [0x70, 0x71, 0x73, 0x73, 0x74, 0x74, 0x79, 0x79, 0x7A, 0x7A][src as usize];
            both(&code, 3, |m, who| {
                let v = m.bus.io[reg];
                let got = if src & 1 == 0 { v & 7 } else { v >> 4 & 7 };
                assert_eq!(got as u32, level.min(5), "{who} : source {src} niveau {level}, registre {reg:02X} = {v:02X}");
            });
        }
    }
}

#[test]
fn bios_clock_and_rtc() {
    std::env::set_var("NGP_FIXED_CLOCK", "1");
    let code = [ld(XHL3, 0x4800, 4), syscall(2), poke(0x4F00, 1), FOREVER.to_vec()].concat();
    both(&code, 3, |m, who| {
        assert_eq!(m.bus.ram[0x4F00], 1);
        assert_eq!(&m.bus.ram[0x4800..0x4807], &[0x01, 0x03, 0x17, 0x12, 0x34, 0x56, 0x16], "{who}");
    });
    for gear in 0..5u32 {
        let code = [ld(RB3, gear, 1), ld(RC3, 0, 1), syscall(1), poke(0x4F00, 1), FOREVER.to_vec()].concat();
        both(&code, 3, |m, who| assert_eq!((m.bus.gear, m.bus.ram[0x4F00]), (gear, 1), "{who}"));
    }
}

#[test]
fn bios_flash() {
    // 512 octets de 4000H vers la position 7_A000H (bloc de 8 Ko d'une puce de 4 Mbits).
    let fill = {
        // LD XIX,4000H ; LD A,0 ; boucle : LD (XIX+),A ; INC 1,A ; CP IX,4200H ; JR NZ
        vec![0x44, 0x00, 0x40, 0x00, 0x00, 0x21, 0x00, 0xF5, 0xF0, 0x41, 0xC9, 0x61, 0xDC, 0xCF, 0x00, 0x42, 0x6E, 0xF5]
    };
    let write = [ld(RA3, 0, 1), ld(RBC3, 2, 2), ld(XHL3, 0x4000, 4), ld(XDE3, 0x7_A000, 4), syscall(6)].concat();
    let code = [fill.clone(), write.clone(), poke(0x4F00, 1), FOREVER.to_vec()].concat();
    both(&code, 60, |m, who| {
        assert_eq!((m.bus.ram[0x4F00], ra3(m)), (1, 0), "{who}");
        let d = &m.bus.chips[0].data;
        assert!((0..512).all(|i| d[0x7_A000 + i] == i as u8), "{who}");
        assert_eq!((d[0x7_9FFF], d[0x7_A200]), (0xFF, 0xFF), "{who}");
        assert_eq!(m.bus.save().len(), 8 + 0x2000, "{who}");
    });
    // Puis effacement : bloc 9 = 7_A000H (7 blocs de 64 Ko, 32 Ko, 8 Ko, 8 Ko, 16 Ko).
    let erase = [ld(RA3, 0, 1), ld(RB3, 9, 1), syscall(8)].concat();
    let code = [fill.clone(), write.clone(), erase, poke(0x4F00, 1), FOREVER.to_vec()].concat();
    both(&code, 120, |m, who| {
        assert_eq!((m.bus.ram[0x4F00], ra3(m)), (1, 0), "{who}");
        assert!(m.bus.chips[0].data[0x7_A000..0x7_C000].iter().all(|&v| v == 0xFF), "{who}");
    });
    // Sauvegarde relue dans une nouvelle machine.
    let code = [fill, write, FOREVER.to_vec()].concat();
    let m = run(&code, None, 60);
    let saved = m.save_ram().unwrap();
    let mut n = Ngp::with(cart(&FOREVER, true), None, false, false, None).unwrap();
    n.load_ram(&saved);
    assert!((0..512).all(|i| n.bus.chips[0].data[0x7_A000 + i] == i as u8));
    // Commandes directes : 20H programme, puis 55H par-dessus : les bits ne font que tomber.
    let cmd = |a: u32, v: u8| {
        let b = a.to_le_bytes();
        vec![0xF2, b[0], b[1], b[2], 0x00, v]
    };
    let unlock = |v: u8| [cmd(0x20_5555, 0xAA), cmd(0x20_2AAA, 0x55), cmd(0x20_5555, v)].concat();
    let code = [unlock(0xA0), cmd(0x27_A000, 0x7F), unlock(0xA0), cmd(0x27_A000, 0xE3), FOREVER.to_vec()].concat();
    assert_eq!(run(&code, None, 2).bus.chips[0].data[0x7_A000], 0x63);
    // Identification : 98 AB en 200000H, lue par LDW WA,(200000H) puis rangée.
    let code = [unlock(0x90), vec![0xD2, 0x00, 0x00, 0x20, 0x20, 0xF1, 0x00, 0x48, 0x50], cmd(0x20_0000, 0xF0), vec![0xD2, 0x00, 0x00, 0x20, 0x20, 0xF1, 0x02, 0x48, 0x50], FOREVER.to_vec()].concat();
    let m = run(&code, None, 2);
    assert_eq!(&m.bus.ram[0x4800..0x4804], &[0x98, 0xAB, b' ', b'L']);
}

#[test]
fn bios_modes_and_serial() {
    for (ra, want) in [(0x10u32, 0u8), (0x00, 0x80)] {
        let code = [ld(RA3, ra, 1), syscall(14), FOREVER.to_vec()].concat();
        both(&code, 3, |m, who| assert_eq!(m.bus.video.mem[0x7E2], want, "{who}"));
    }
    // Liaison : initialisation, réception vide, états nuls.
    let code = [syscall(0x10), poke(0x4F00, 1), FOREVER.to_vec()].concat();
    both(&code, 3, |m, who| assert_eq!(m.bus.ram[0x4F00], 1, "{who}"));
    let code = [syscall(0x10), syscall(0x14), poke(0x4F00, 1), FOREVER.to_vec()].concat();
    both(&code, 3, |m, who| assert_eq!((m.bus.ram[0x4F00], ra3(m)), (1, 1), "{who}"));
    for n in [0x17, 0x18] {
        let code = [syscall(0x10), syscall(n), poke(0x4F00, 1), FOREVER.to_vec()].concat();
        both(&code, 3, |m, who| assert_eq!((m.bus.ram[0x4F00], ra3(m)), (1, 0), "{who} {n:02X}"));
    }
    for (n, v) in [(0x15u8, 0u8), (0x16, 1)] {
        let code = [syscall(0x10), syscall(n), FOREVER.to_vec()].concat();
        both(&code, 3, |m, who| assert_eq!(m.bus.io[0xB2] & 1, v, "{who} {n:02X}"));
    }
    // Alarmes : acceptées.
    for n in [9u8, 11] {
        let code = [ld(RBC3, 0x1235, 2), ld(0x36, 0x17, 1), syscall(n), poke(0x4F00, 1), FOREVER.to_vec()].concat();
        both(&code, 3, |m, who| assert_eq!((m.bus.ram[0x4F00], ra3(m)), (1, 0), "{who} {n}"));
    }
    // Table FFFE00H au lieu de SWI 1 : LDF 3 ; LD XIX,(FFFE14H) ; CALL (XIX) (police).
    let code = [ld(RA3, 3, 1), vec![0x17, 0x03, 0xE2, 0x14, 0xFE, 0xFF, 0x24, 0xB4, 0xE8], poke(0x4F00, 1), FOREVER.to_vec()].concat();
    both(&code, 30, |m, who| {
        assert_eq!(m.bus.ram[0x4F00], 1, "{who}");
        assert!(m.bus.video.mem[0x2000 + 0x410..0x2000 + 0x420].iter().any(|&v| v != 0), "{who}");
    });
    // Extinction : la console s'arrête.
    let code = [ld(RA3, 3, 1), syscall(0), poke(0x4F00, 1), FOREVER.to_vec()].concat();
    both(&code, 30, |m, who| assert_eq!((m.bus.ram[0x4F00], m.core.st.halted), (0, 1), "{who}"));
}

/// Manette et routine de trame du jeu ; temporisateur 0 sur le signal de ligne.
#[test]
fn interrupts() {
    // 4F10H compte les trames, 4F12H les lignes : vecteurs en 6FCCH et 6FD4H.
    let vec = |a: u16, t: u32| t.to_le_bytes().iter().enumerate().flat_map(|(i, &b)| poke(a + i as u16, b)).collect::<Vec<_>>();
    let mut code = [
        vec(0x6FCC, 0x20_0180),
        vec(0x6FD4, 0x20_0190),
        poke(0x24, 0x00),
        poke(0x22, 0x01),
        poke(0x20, 0x81),
        poke(0x73, 0x03),
        poke(0x4F10, 0),
        poke(0x4F12, 0),
        poke(0x4F13, 0),
        EI0.to_vec(),
        FOREVER.to_vec(),
    ]
    .concat();
    code.resize(0x150, 0);
    // INC 1,(4F10H) ; LD (6FH),4EH ; LD A,(6F82H) ; LD (4F20H),A ; RETI
    code[0x140..0x150].copy_from_slice(&[0xC1, 0x10, 0x4F, 0x61, 0x08, 0x6F, 0x4E, 0x07, 0, 0, 0, 0, 0, 0, 0, 0]);
    code.extend([0xD1, 0x12, 0x4F, 0x61, 0x07]);
    for b in [None, real()] {
        let mut m = Ngp::with(cart(&code, true), b, false, false, None).unwrap();
        m.run_frame(0);
        m.run_frame(0);
        let at = |m: &Ngp| (m.bus.ram[0x4F10], u16::from_le_bytes([m.bus.ram[0x4F12], m.bus.ram[0x4F13]]));
        let (f0, l0) = at(&m);
        for _ in 0..10 {
            m.run_frame(0x11);
        }
        let (f1, l1) = at(&m);
        assert_eq!((f1.wrapping_sub(f0), l1.wrapping_sub(l0)), (10, 1520), "trames et lignes (152 par image)");
        assert_eq!(m.bus.ram[0x6F82] & 0x7F, 0x11, "manette");
        assert_eq!(m.resets, 0);
    }
}

/// Micro-DMA : le temporisateur 0 déclenche un octet par ligne, l'interruption de fin se lève à zéro.
#[test]
fn micro_dma() {
    let mut table = Vec::new();
    for i in 0..152u32 {
        table.push((i * 7) as u8);
    }
    let cr = |op: &[u8], cr: u8| [op, &[cr]].concat();
    let code = [
        // XWA = source, LDC DMAS0,XWA ; XWA = 4800H, LDC DMAD0,XWA ; WA = 152, LDC DMAC0,WA ; A = 0, LDC DMAM0,A
        vec![0x40, 0x00, 0x02, 0x20, 0x00],
        cr(&[0xE8, 0x2E], 0x00),
        vec![0x40, 0x00, 0x48, 0x00, 0x00],
        cr(&[0xE8, 0x2E], 0x10),
        vec![0x30, 152, 0],
        cr(&[0xD8, 0x2E], 0x20),
        vec![0x21, 0x08],
        cr(&[0xC9, 0x2E], 0x22),
        poke(0x7C, 0x10),
        poke(0x24, 0x00),
        poke(0x22, 0x01),
        poke(0x79, 0x04),
        EI0.to_vec(),
        // vecteur de fin en 6FF0H : compte en 4F10H
        vec![0x40, 0x80, 0x01, 0x20, 0x00, 0xF1, 0xF0, 0x6F, 0x60],
        poke(0x4F10, 0),
        poke(0x20, 0x81),
        FOREVER.to_vec(),
    ]
    .concat();
    let mut code = code;
    code.resize(0x140, 0);
    code.extend([0xC1, 0x10, 0x4F, 0x61, 0x07]);
    code.resize(0x1C0, 0);
    code.extend(&table);
    for b in [None, real()] {
        let mut m = Ngp::with(cart(&code, true), b, false, false, None).unwrap();
        for _ in 0..3 {
            m.run_frame(0);
        }
        assert_eq!(m.bus.ram[0x4800], table[151]);
        assert_eq!((m.bus.ram[0x4F10], m.bus.io[0x7C], m.core.st.r[DMAC] & 0xFFFF), (1, 0, 0));
        assert_eq!((m.core.st.r[DMAS], m.core.st.r[DMAD]), (0x20_0200 + 152, 0x4800));
    }
}

/// Image : plans, sprites chaînés et leurs priorités, fenêtre, fond, négatif, mode compatible.
#[test]
fn picture() {
    let mut v = video::Video::new(false);
    let col = |v: &mut video::Video, i: usize, c: u16| {
        v.mem[0x200 + 2 * i] = c as u8;
        v.mem[0x201 + 2 * i] = (c >> 8) as u8;
    };
    v.mem[0x118] = 0x80;
    col(&mut v, 0xF0, 0x00F); // fond : rouge
    col(&mut v, 0xF8, 0xF00); // dehors : bleu
    col(&mut v, 64 + 1, 0x0F0); // plan 1, palette 0, couleur 1 : vert
    col(&mut v, 128 + 1, 0xFFF); // plan 2 : blanc
    col(&mut v, 4 + 1, 0x0FF); // sprites, palette 1, couleur 1 : jaune
    col(&mut v, 8 + 1, 0xF0F); // palette 2 : violet
    // Caractère 1 : quatre points de couleur 1 à gauche ; caractère 2 : plein.
    for y in 0..8 {
        v.mem[0x2000 + 16 + 2 * y + 1] = 0x55;
        v.mem[0x2000 + 32 + 2 * y] = 0x55;
        v.mem[0x2000 + 32 + 2 * y + 1] = 0x55;
    }
    v.mem[0x1000] = 1; // plan 1, case 0 : caractère 1
    v.mem[0x1002] = 1;
    v.mem[0x1003] = 0x80; // case 1 : retourné
    v.mem[0x1800 + 4] = 2; // plan 2, case 2
    v.begin_line();
    v.draw(0);
    let px = |v: &video::Video, x: usize| v.frame[x] & 0xFF_FFFF;
    let (red, green, white, yellow, purple, blue) = (0x0000FF, 0x00FF00, 0xFF_FFFF, 0x00FFFF, 0xFF00FF, 0xFF_0000);
    assert_eq!((px(&v, 0), px(&v, 3), px(&v, 4), px(&v, 8), px(&v, 12), px(&v, 16)), (green, green, red, red, green, white));
    // Sprite 0 (priorité milieu) devant le plan du fond, derrière l'autre ; sprite 1 chaîné à +8.
    v.mem[0x800..0x808].copy_from_slice(&[2, 0x10, 0, 0, 2, 0x10 | 0x06, 16, 0]);
    v.mem[0xC00] = 1;
    v.mem[0xC01] = 2;
    v.draw(0);
    assert_eq!((px(&v, 0), px(&v, 5), px(&v, 16)), (green, yellow, purple));
    v.mem[0x801] = 0x18;
    v.draw(0);
    assert_eq!(px(&v, 0), yellow);
    // Priorité des plans inversée : le plan 2 passe devant le sprite du milieu, dès la ligne suivante.
    v.mem[0x30] = 0x80;
    v.draw(0);
    assert_eq!(px(&v, 16), purple);
    v.begin_line();
    v.draw(0);
    assert_eq!(px(&v, 16), white);
    // Défilement et décalage des sprites.
    v.mem[0x32] = 4;
    v.mem[0x20] = 2;
    v.begin_line();
    v.draw(0);
    assert_eq!((px(&v, 10), px(&v, 11), px(&v, 1), px(&v, 2)), (green, green, red, yellow));
    // Fenêtre.
    (v.mem[2], v.mem[4]) = (4, 8);
    v.draw(0);
    assert_eq!((px(&v, 3), px(&v, 4), px(&v, 12)), (blue, yellow, blue));
    // Négatif.
    v.mem[0x12] = 0x80;
    v.begin_line();
    v.draw(0);
    assert_eq!(px(&v, 3), 0x00FFFF);
    // Mode compatible : code de palette, niveau de la table, palette de 12 bits.
    let mut v = video::Video::new(false);
    v.mem[0x7E2] = 0x80;
    for (i, c) in [0xFFFu16, 0xDDD, 0xBBB, 0x999, 0x777, 0x444, 0x333, 0].into_iter().enumerate() {
        for p in 0..8 {
            col(&mut v, 0xC0 + p * 8 + i, c);
        }
    }
    v.mem[0x109] = 5;
    v.mem[0x10D] = 2;
    v.mem[0x2000 + 17] = 0x40;
    (v.mem[0x1000], v.mem[0x1002], v.mem[0x1003]) = (1, 1, 0x20);
    v.begin_line();
    v.draw(0);
    assert_eq!((px(&v, 0), px(&v, 8)), (0x44_4444, 0xBB_BBBB));
    let mut m = video::Video::new(true);
    m.mem[0x109] = 7;
    m.mem[0x2000 + 17] = 0x40;
    m.mem[0x1000] = 1;
    m.begin_line();
    m.draw(0);
    assert_eq!((px(&m, 0), px(&m, 1)), (0, 0xFF_FFFF));
}

/// Son : fréquence d'une voie carrée, panoramique, bruit, convertisseurs.
#[test]
fn sound_chip() {
    let mut p = sound::T6w28::new();
    p.enabled = true;
    // 1 kHz : période 96 (3,072 MHz / 32 / 96), à gauche seulement.
    for (side, v) in [(1, 0x80), (1, 0x06), (1, 0x90), (0, 0x9F), (1, 0xBF), (1, 0xDF), (1, 0xFF), (0, 0xBF), (0, 0xDF), (0, 0xFF)] {
        p.write(side, v);
    }
    p.run_to(3_072_000);
    let left: Vec<i16> = p.out.iter().step_by(2).copied().collect();
    let right: Vec<i16> = p.out.iter().skip(1).step_by(2).copied().collect();
    assert!((44_099..=44_100).contains(&left.len()));
    let ups = left.windows(2).filter(|w| w[0] < 0 && w[1] >= 0).count();
    assert!((998..=1002).contains(&ups), "{ups} périodes en une seconde");
    assert!(right.iter().all(|&v| v == 0));
    // Volume : 2 dB par cran.
    let peak = |p: &mut sound::T6w28, v: u8, t: &mut u64| {
        p.out.clear();
        p.write(1, 0x90 | v);
        *t += 300_000;
        p.run_to(*t);
        *p.out.iter().max().unwrap() as f64
    };
    let mut t = 3_072_000;
    let (a, b) = (peak(&mut p, 0, &mut t), peak(&mut p, 5, &mut t));
    assert!(((a / b).log10() * 20.0 - 10.0).abs() < 0.2);
    // Bruit blanc à droite : ni périodique à court terme, ni nul.
    p.out.clear();
    p.write(1, 0x9F);
    p.write(0, 0xE4);
    p.write(0, 0xF0);
    p.run_to(t + 3_072_000);
    let right: Vec<i16> = p.out.iter().skip(1).step_by(2).copied().collect();
    let edges = right.windows(2).filter(|w| (w[0] < 0) != (w[1] < 0)).count();
    // Un pas tous les 512 cycles : 6000 par seconde, un changement sur deux en moyenne.
    assert!((2700..=3300).contains(&edges), "{edges}");
    // Convertisseurs : droite (A2) et gauche (A3).
    let mut q = sound::T6w28::new();
    q.dac = [0xFF, 0x00];
    q.run_to(100_000);
    let last = &q.out[q.out.len() - 2..];
    assert!(last[0] < -8000 && last[1] > 8000);
}

/// Z80 : programme qui répond par l'octet d'échange et lève l'interruption du processeur principal.
#[test]
fn sound_cpu() {
    // Z80 : 0 : LD A,55H ; LD (8000H),A ; LD (C000H),A ; HALT ; JR -2
    let z = [0x3E, 0x55, 0x32, 0x00, 0x80, 0x32, 0x00, 0xC0, 0x76, 0x18, 0xFD];
    let mut code: Vec<u8> = z.iter().enumerate().flat_map(|(i, &b)| poke(0x7000 + i as u16, b)).collect();
    code.extend([0x40, 0x80, 0x01, 0x20, 0x00, 0xF1, 0xD0, 0x6F, 0x60]); // (6FD0H) = 200180H
    code.extend([poke(0x4F10, 0), poke(0x71, 0x34), EI0.to_vec(), poke(0xB9, 0x55), FOREVER.to_vec()].concat());
    code.resize(0x140, 0);
    code.extend([0xC1, 0x10, 0x4F, 0x61, 0xC0, 0xBC, 0x21, 0xF1, 0x11, 0x4F, 0x41, 0x07]); // INC (4F10) ; A = (BC) ; (4F11) = A
    for b in [None, real()] {
        let mut m = Ngp::with(cart(&code, true), b, false, false, None).unwrap();
        for _ in 0..3 {
            m.run_frame(0);
        }
        assert_eq!((m.bus.ram[0x4F10], m.bus.ram[0x4F11]), (1, 0x55));
    }
}

/// Code réécrit en RAM : le nouveau est exécuté.
#[test]
fn self_modifying() {
    // Copie en 5000H : INC 1,(4F10H) ; RET, l'appelle, remplace INC par DEC, l'appelle.
    let body = [0xC1, 0x10, 0x4F, 0x61, 0x0E];
    let mut code: Vec<u8> = body.iter().enumerate().flat_map(|(i, &b)| poke(0x5000 + i as u16, b)).collect();
    code.extend(poke(0x4F10, 0x10));
    let call = [0x1C, 0x00, 0x50];
    code.extend([call, call, call].concat());
    code.extend(poke(0x5003, 0x69));
    code.extend(call);
    code.extend(poke(0x5003, 0x64));
    code.extend([call, call].concat());
    code.extend(FOREVER);
    for verify in [false, true] {
        let mut m = Ngp::with(cart(&code, true), None, false, false, None).unwrap();
        m.set_verify(verify);
        m.run_frame(0);
        assert_eq!(m.bus.ram[0x4F10], 0x10 + 3 - 1 + 8);
        assert_eq!(m.core.bad, 0, "{:?}", m.core.notes);
    }
}

/// Chien de garde : un programme qui ne le remet pas à zéro lève INTWD.
#[test]
fn watchdog() {
    let m = run(&FOREVER, None, 70);
    assert_eq!(m.resets, 1);
    let fed = [poke(0x6F, 0x4E), vec![0x68, 0xF9]].concat();
    assert_eq!(run(&fed, None, 130).resets, 0);
    let off = [poke(0x6E, 0x00), poke(0x6F, 0xB1), FOREVER.to_vec()].concat();
    assert_eq!(run(&off, None, 130).resets, 0);
}

/// Calendrier : passage d'année et 29 février.
#[test]
fn calendar() {
    let mut m = run(&FOREVER, None, 1);
    for (from, to) in [([99, 12, 31, 23, 59, 59, 5], [0u8, 1, 1, 0, 0, 0, 6]), ([4, 2, 28, 23, 59, 59, 0], [4, 2, 0x29, 0, 0, 0, 1]), ([5, 2, 28, 23, 59, 59, 0], [5, 3, 1, 0, 0, 0, 1]), ([5, 9, 9, 9, 9, 9, 0], [5, 9, 9, 9, 9, 0x10, 0])] {
        m.bus.set_clock(from);
        m.bus.run_to(m.bus.now + CLOCK as u64);
        assert_eq!(&m.bus.io[0x91..0x98], &to, "{from:?}");
    }
}

/// Démarrage par le vrai BIOS : réglages, présentation, puis le jeu ; son état comparé au nôtre.
#[test]
fn real_boot() {
    let Some(b) = real() else { return };
    std::env::set_var("NGP_FIXED_CLOCK", "1");
    let mut m = Ngp::with(cart(&[&EI0[..], &FOREVER[..]].concat(), true), Some(b.clone()), false, true, None).unwrap();
    m.set_verify(true);
    let mut f = 0;
    while !(0x20_0000..0x40_0000).contains(&m.core.st.pc) && f < 4000 {
        m.run_frame(if f > 300 && f % 100 < 5 { 0x10 } else { 0 });
        f += 1;
    }
    println!("jeu lancé à l'image {f}, {} blocs comparés, {} différents", m.core.run, m.core.bad);
    assert!(f < 4000);
    assert_eq!(m.core.bad, 0, "{:?}", m.core.notes);
    let n = Ngp::with(cart(&[&EI0[..], &FOREVER[..]].concat(), true), Some(b), false, false, None).unwrap();
    println!("registres {:X?}\n   nôtres {:X?}", &m.core.st.r[..20], &n.core.st.r[..20]);
    // Ce que la documentation promet au jeu est identique.
    for a in (0x6C00..0x6C14).chain(0x6C58..0x6C5A).chain(0x6C7A..0x6C7E).chain(0x6F80..0x6F88).chain([0x6F91]).chain(0x6FB8..0x7000) {
        assert_eq!(m.bus.ram[a], n.bus.ram[a], "{a:04X}");
    }
    for a in (0x20..0x30).chain(0x50..0x5C).chain(0x68..0x80).chain(0xB2..0xBA) {
        // Les demandes en attente (70-7A) dépendent de l'instant.
        let mask = if (0x70..0x7B).contains(&a) { 0x77 } else { 0xFF };
        assert_eq!(m.bus.io[a] & mask, n.bus.io[a] & mask, "registre {a:02X}");
    }
    // Tables de niveaux (8100-8117) : restes de l'écran du BIOS.
    for a in (0..0x40).chain([0x118]).chain(0x380..0x3F0) {
        assert_eq!(m.bus.video.mem[a], n.bus.video.mem[a], "registre vidéo {a:04X}");
    }
    assert_eq!((m.bus.video.mem[0x7E2], m.core.st.r[XSP], m.core.st.sr() & 0xFF00), (n.bus.video.mem[0x7E2], 0x6C00, n.core.st.sr() & 0xFF00));
    for a in 0x6C00..0x7000 {
        if m.bus.ram[a] != n.bus.ram[a] {
            print!("{a:04X}:{:02X}/{:02X} ", m.bus.ram[a], n.bus.ram[a]);
        }
    }
    println!();
    for a in 0..256 {
        if m.bus.io[a] != n.bus.io[a] {
            print!("io{a:02X}:{:02X}/{:02X} ", m.bus.io[a], n.bus.io[a]);
        }
    }
    println!();
    for a in 0..0x800 {
        if m.bus.video.mem[a] != n.bus.video.mem[a] {
            print!("{:04X}:{:02X}/{:02X} ", a + 0x8000, m.bus.video.mem[a], n.bus.video.mem[a]);
        }
    }
    println!();
}
