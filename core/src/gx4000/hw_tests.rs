//! Essais du matériel de la GX4000, sans processeur : ports et registres écrits directement, balayage avancé
//! caractère par caractère.
use super::*;
use crate::gx4000::cart;

const LINE: u64 = 64;
const FRAME: u64 = 312 * LINE;
const BLACK: u32 = 0xFF00_0000;
const WHITE: u32 = 0xFFFF_FFFF;
const RED: u32 = 0xFF00_00FF;
const GREEN: u32 = 0xFF00_FF00;
const BLUE: u32 = 0xFFFF_0000;

/// Registres de l'ASIC ouverts et visibles en 4000-7FFF, écran ordinaire (40 × 25 caractères en C000).
fn bus() -> Bus {
    let mut b = Bus::new(vec![0; 0x8000]);
    b.unlocked = true;
    b.rmr2 = 0x18;
    b.scan.crtc.r[12] = 0x30;
    b
}
fn run(b: &mut Bus, micros: u64) {
    let t = b.done + micros;
    b.sync(t);
}
/// Couleur 12 bits (vert, rouge, bleu) de l'entrée `i` de la palette.
fn color(b: &mut Bus, i: u16, grb: u16) {
    b.asic_write(0x6400 + 2 * i, grb as u8);
    b.asic_write(0x6401 + 2 * i, (grb >> 8) as u8);
}
/// Pixel de l'image, compté depuis le coin de l'affichage (pixels du mode 1).
fn px(b: &Bus, x: i32, y: i32) -> u32 {
    b.frame[((y + 36) * W as i32 + x + 32) as usize]
}
/// Adresse en mémoire de l'octet `col` de la ligne `y` de l'écran en C000.
fn at(y: usize, col: usize) -> usize {
    0xC000 + (y & 7) * 0x800 + (y >> 3) * 80 + col
}
/// Avance jusqu'au prochain caractère où `f` devient vrai ; rend les microsecondes passées.
fn until(b: &mut Bus, f: impl Fn(&Bus) -> bool) -> u64 {
    for n in 1..=4 * FRAME {
        run(b, 1);
        if f(b) {
            return n;
        }
    }
    panic!("jamais");
}
fn line(b: &Bus) -> u32 {
    b.scan.crtc.vcc as u32 * 8 + b.scan.crtc.ra as u32
}
fn out(b: &mut Bus, port: u16, v: u8) {
    b.port_out(port, v);
}
fn unlock(b: &mut Bus, tail: &[u8]) {
    for v in [0xFF, 0x00].iter().chain(&UNLOCK).chain(tail) {
        b.port_out(0xBC00, *v);
    }
}

#[test]
fn cpr_file() {
    let mut f = b"RIFF\0\0\0\0AMS!".to_vec();
    for (id, data) in [(&b"cb00"[..], &[1u8, 2, 3, 4][..]), (b"fmt ", &[7, 7]), (b"cb02", &[9, 9, 9]), (b"cb40", &[5])] {
        f.extend(id);
        f.extend((data.len() as u32).to_le_bytes());
        f.extend(data);
        f.extend(&[0][..data.len() & 1]);
    }
    let pages = cart::load(&f).unwrap();
    // Trois pages : arrondi à quatre ; blocs inconnus et numéros au-delà de 31 ignorés.
    assert_eq!(pages.len(), 4 * cart::PAGE);
    assert_eq!(&pages[..5], &[1, 2, 3, 4, 0]);
    assert_eq!(&pages[2 * cart::PAGE..2 * cart::PAGE + 4], &[9, 9, 9, 0]);
    assert!(pages[cart::PAGE..2 * cart::PAGE].iter().all(|&b| b == 0));
    // Image brute : telle quelle, arrondie ; trop courte ou sans page : refusée.
    let raw: Vec<u8> = (0..3 * cart::PAGE).map(|i| (i / cart::PAGE) as u8 + 1).collect();
    let pages = cart::load(&raw).unwrap();
    assert_eq!((pages.len(), pages[0], pages[2 * cart::PAGE], pages[3 * cart::PAGE]), (4 * cart::PAGE, 1, 3, 0));
    assert!(cart::load(&[0; 16]).is_err());
    assert!(cart::load(b"RIFF\0\0\0\0AMS!").is_err());
}

#[test]
fn unlock_sequence() {
    let mut b = Bus::new(vec![0; 0x8000]);
    // Fermé : le bit 5 du registre de configuration est ignoré (c'est le registre ordinaire qui est écrit).
    out(&mut b, 0x7F00, 0xB8);
    assert_eq!((b.unlocked, b.rmr2, b.rom_off), (false, 0, 8));
    out(&mut b, 0x7F00, 0x80);
    // Séquence incomplète, ou avec une faute : rien.
    unlock(&mut b, &[]);
    assert!(!b.unlocked);
    for v in [0xFF, 0x00, 0xFF, 0x77, 0xB3, 0x51, 0xA8, 0xD4, 0x62, 0x39, 0x9C, 0x46, 0x2B, 0x14, 0x8A, 0xCD, 0xEE] {
        b.port_out(0xBC00, v);
    }
    assert!(!b.unlocked);
    // Séquence complète ; l'octet qui suit CD est quelconque.
    unlock(&mut b, &[0xCD, 0x12]);
    assert!(b.unlocked);
    out(&mut b, 0x7F00, 0xB8);
    assert_eq!((b.rmr2, b.rom_off), (0x18, 0));
    // Le port de sélection reste celui du CRTC.
    assert_eq!(b.scan.crtc.sel, 0x12);
    // La même sans CD : refermé, le second registre garde sa valeur.
    unlock(&mut b, &[0xEE]);
    assert!(!b.unlocked);
    out(&mut b, 0x7F00, 0xA2);
    assert_eq!(b.rmr2, 0x18);
    // Resynchronisation au milieu d'une séquence fausse.
    for v in [0x55, 0x00, 0xFF, 0x77, 0x01, 0x00] {
        b.port_out(0xBC00, v);
    }
    unlock(&mut b, &[0xCD, 0x00]);
    assert!(b.unlocked);
}

#[test]
fn paging() {
    let cart: Vec<u8> = (0..8 * cart::PAGE).map(|i| (i / cart::PAGE) as u8 + 0xA0).collect();
    let mut b = Bus::new(cart);
    b.ram.fill(0x11);
    // Mise sous tension : page 0 en bas, page 1 en haut, mémoire vive entre les deux.
    assert_eq!([b.byte(0x0000), b.byte(0x3FFF), b.byte(0x4000), b.byte(0x8000), b.byte(0xC000)], [0xA0, 0xA0, 0x11, 0x11, 0xA1]);
    // Les écritures vont toujours en mémoire vive.
    b.write(0x0010, 0x22);
    b.write(0xC010, 0x33);
    assert_eq!((b.ram[0x10], b.ram[0xC010], b.byte(0x10), b.byte(0xC010)), (0x22, 0x33, 0xA0, 0xA1));
    // ROM haute : 7 → page 3, autre → page 1, bit 7 → page de la cartouche (repliée sur sa taille).
    for (sel, page) in [(7, 0xA3), (0, 0xA1), (0x85, 0xA5), (0x9F, 0xA7), (0x80, 0xA0)] {
        out(&mut b, 0xDF00, sel);
        assert_eq!(b.byte(0xFFFF), page, "{sel:02X}");
    }
    // Registre de configuration : bit 2, ROM basse débranchée ; bit 3, ROM haute.
    out(&mut b, 0x7F00, 0x84);
    assert_eq!((b.byte(0x10), b.byte(0xC010)), (0x22, 0xA0));
    out(&mut b, 0x7F00, 0x88);
    assert_eq!((b.byte(0x10), b.byte(0xC010)), (0xA0, 0x33));
    out(&mut b, 0x7F00, 0x80);
    // Second registre : page et place de la ROM basse, registres de l'ASIC.
    unlock(&mut b, &[0xCD, 0xEE]);
    out(&mut b, 0x7F00, 0xA0 | 0x08 | 2);
    assert_eq!([b.byte(0x0000), b.byte(0x4000), b.byte(0x8000)], [0x11, 0xA2, 0x11]);
    out(&mut b, 0x7F00, 0xA0 | 0x10 | 5);
    assert_eq!([b.byte(0x0000), b.byte(0x4000), b.byte(0x8000)], [0x11, 0x11, 0xA5]);
    out(&mut b, 0x7F00, 0xA0 | 0x18 | 3);
    assert_eq!((b.byte(0x0000), b.byte(0x1234)), (0xA3, 0xA3));
    assert!(matches!(b.area(0x4000), Area::Asic) && matches!(b.area(0x7FFF), Area::Asic));
    // Sous les registres, la mémoire vive n'est ni lue ni écrite.
    b.write(0x6800, 0x77);
    assert_eq!((b.ram[0x6800], b.scan.pri, b.read(0x5000)), (0x11, 0x77, 0xB0));
    out(&mut b, 0x7F00, 0xA0);
    assert_eq!((b.byte(0x0000), b.byte(0x6800)), (0xA0, 0x11));
    // La mémoire étendue n'existe pas.
    out(&mut b, 0x7F00, 0xC4);
    assert_eq!(b.byte(0x4000), 0x11);
}

#[test]
fn palette() {
    let mut b = bus();
    // Gate Array : encre 0 en rouge vif, bordure en blanc vif, encre 5 en « pastel » (demi-teintes).
    for (pen, hw, grb) in [(0x00, 0x4C, 0x0F0), (0x10, 0x4B, 0xFFF), (0x05, 0x5F, 0x66F), (0x0F, 0x54, 0x000)] {
        out(&mut b, 0x7F00, pen);
        out(&mut b, 0x7F00, hw);
        let i = if pen == 0x10 { 16 } else { pen as usize };
        assert_eq!(b.palette[i], grb, "{hw:02X}");
    }
    assert_eq!((b.asic_read(0x6400), b.asic_read(0x6401), b.asic_read(0x6420), b.asic_read(0x6421)), (0xF0, 0x00, 0xFF, 0x0F));
    // ASIC : rouge 5, bleu A, vert C ; le second octet n'a que quatre bits.
    b.asic_write(0x6402, 0x5A);
    b.asic_write(0x6403, 0xFC);
    assert_eq!((b.palette[1], b.asic_read(0x6403)), (0xC5A, 0x0C));
    // À l'écran (mode 1) : l'octet F0 donne quatre pixels d'encre 1, 0F d'encre 2, 00 d'encre 0.
    color(&mut b, 2, 0x00F);
    b.ram[at(0, 0)] = 0xF0;
    b.ram[at(0, 1)] = 0x0F;
    run(&mut b, 2 * FRAME);
    assert_eq!([px(&b, 0, 0), px(&b, 3, 0), px(&b, 4, 0), px(&b, 8, 0), px(&b, -1, 0), px(&b, 0, -1), px(&b, 320, 199)], [0xFFAA_CC55, 0xFFAA_CC55, BLUE, RED, WHITE, WHITE, WHITE]);
    assert_eq!(px(&b, 319, 199), RED);
    // Mode 0 : deux pixels larges par octet, seize encres ; mode 2 : huit pixels fins, moyennés deux à deux.
    color(&mut b, 10, 0x0F0);
    color(&mut b, 5, 0xF00);
    b.ram[at(1, 0)] = 0b0101_1010;
    b.ram[at(2, 0)] = 0b1010_1100;
    color(&mut b, 0, 0x000);
    out(&mut b, 0x7F00, 0x80);
    run(&mut b, FRAME);
    assert_eq!([px(&b, 0, 1), px(&b, 1, 1), px(&b, 2, 1), px(&b, 3, 1)], [RED, RED, GREEN, GREEN]);
    out(&mut b, 0x7F00, 0x82);
    color(&mut b, 1, 0xFFF);
    run(&mut b, FRAME);
    assert_eq!([px(&b, 0, 2), px(&b, 1, 2), px(&b, 2, 2), px(&b, 3, 2)], [0xFF7F_7F7F, 0xFF7F_7F7F, WHITE, BLACK]);
}

#[test]
fn crtc_counters() {
    let mut b = bus();
    let top = |b: &Bus| b.scan.crtc.hcc == 0 && line(b) == 0;
    until(&mut b, top);
    // 312 lignes de 64 caractères.
    assert_eq!(until(&mut b, top), FRAME);
    // HSYNC : 14 caractères à partir du 46e ; VSYNC : 8 lignes à partir de la rangée 30 ; affichage 40 × 200.
    let (mut hs, mut vs, mut shown) = (Vec::new(), Vec::new(), 0);
    for _ in 0..FRAME {
        let (c, l) = (b.scan.crtc.clone(), line(&b));
        run(&mut b, 1);
        if (c.hsync || b.scan.crtc.hsync) && l == 0 {
            hs.push(c.hcc);
        }
        if b.scan.crtc.vsync && b.scan.crtc.hcc == 0 {
            vs.push(line(&b));
        }
        shown += (c.vdisp && c.hcc < c.r[1]) as u32;
    }
    assert_eq!((hs, shown), ((46..60).collect::<Vec<_>>(), 40 * 200));
    assert_eq!(vs, (240..248).collect::<Vec<_>>());
    assert_eq!(b.port_in(0xF500) & 1, 0);
    until(&mut b, |b| b.scan.crtc.vsync);
    assert_eq!(b.port_in(0xF500), 0x7F);
    // Largeurs nulles : 16.
    out(&mut b, 0xBC00, 3);
    out(&mut b, 0xBD00, 0x00);
    until(&mut b, |b| b.scan.crtc.hcc == 46);
    assert_eq!(until(&mut b, |b| !b.scan.crtc.hsync), 16);
    until(&mut b, |b| !b.scan.crtc.vsync);
    until(&mut b, |b| b.scan.crtc.vsync);
    assert_eq!(until(&mut b, |b| !b.scan.crtc.vsync), 16 * LINE);
    // Ajustement vertical : 5 lignes de plus ; puis 20 rangées de 4 lignes.
    out(&mut b, 0xBC00, 5);
    out(&mut b, 0xBD00, 5);
    until(&mut b, top);
    assert_eq!(until(&mut b, top), FRAME + 5 * LINE);
    for (r, v) in [(5, 0), (4, 19), (9, 3), (0, 49)] {
        out(&mut b, 0xBC00, r);
        out(&mut b, 0xBD00, v);
    }
    until(&mut b, top);
    assert_eq!(until(&mut b, top), 20 * 4 * 50);
    // Lecture : registres 12 à 15 seulement (ports BE et BF), les autres par les sélections 4 à 7 modulo 8.
    for (r, v) in [(12, 0x34), (13, 0x56), (14, 0x12), (15, 0x9A), (1, 40)] {
        out(&mut b, 0xBC00, r);
        out(&mut b, 0xBD00, v);
    }
    for (sel, v) in [(12, 0x34), (13, 0x56), (14, 0x12), (15, 0x9A), (4, 0x34), (21, 0x56), (0, 0)] {
        out(&mut b, 0xBC00, sel);
        assert_eq!((b.port_in(0xBF00), b.port_in(0xBE00)), (v, v), "{sel}");
    }
    // Adresse de l'écran prise au début de l'image, avancée de R1 par rangée.
    until(&mut b, top);
    assert_eq!(b.scan.crtc.ma_row, 0x3456);
    until(&mut b, |b| b.scan.crtc.vcc == 1);
    assert_eq!(b.scan.crtc.ma_row, 0x3456 + 40);
}

/// Interruptions du compteur de 52 lignes : moments (ligne, caractère) de leur naissance sur une image.
fn raster_times(b: &mut Bus, micros: u64) -> Vec<(u32, u8)> {
    let mut v = Vec::new();
    for _ in 0..micros {
        let at = (line(b), b.scan.crtc.hcc);
        run(b, 1);
        if b.raster_irq {
            v.push(at);
            b.int_ack();
        }
    }
    v
}

#[test]
fn raster_interrupt() {
    let mut b = bus();
    let top = |b: &Bus| b.scan.crtc.hcc == 0 && line(b) == 0;
    run(&mut b, 2 * FRAME);
    until(&mut b, top);
    b.int_ack();
    // Six par image : à la fin (59e caractère) du deuxième HSYNC après le début de VSYNC, puis toutes les 52 lignes.
    let t = raster_times(&mut b, FRAME);
    assert_eq!(t, [33, 85, 137, 189, 241, 293].map(|l| (l, 59)));
    // Non acquittée, elle reste demandée ; le bit 4 du registre de configuration l'efface et remet le compteur à zéro.
    until(&mut b, |b| b.raster_irq);
    run(&mut b, 10 * LINE);
    assert!(b.irq() && b.scan.r52 == 10);
    out(&mut b, 0x7F00, 0x90 | 1);
    assert!(!b.irq() && b.scan.r52 == 0);
    assert_eq!(line(&b), 43);
    // Compteur décalé : les suivantes aux lignes 95, 147 et 199 ; au VSYNC (ligne 241) il vaut 42, plus de 32 :
    // interruption et remise à zéro, la suite est de nouveau calée sur l'image.
    let t = raster_times(&mut b, FRAME);
    assert_eq!(t.iter().map(|x| x.0).collect::<Vec<_>>(), [95, 147, 199, 241, 293, 33]);
    // Acquittement tardif : le bit 5 du compteur est effacé, les suivantes sont retardées d'autant ; au VSYNC
    // le compteur (20) est sous 32 : remis à zéro sans interruption.
    until(&mut b, |b| b.raster_irq);
    assert_eq!(line(&b), 85);
    until(&mut b, |b| line(b) == 125 && b.scan.crtc.hcc == 0);
    assert_eq!(b.scan.r52, 39);
    b.int_ack();
    assert_eq!((b.scan.r52, b.irq()), (7, false));
    let t = raster_times(&mut b, (312 - 125) * LINE);
    assert_eq!(t.iter().map(|x| x.0).collect::<Vec<_>>(), [169, 221, 293]);
}

#[test]
fn programmable_interrupt() {
    let mut b = bus();
    let top = |b: &Bus| b.scan.crtc.hcc == 0 && line(b) == 0;
    // Rangée 10, ligne 3 : une seule interruption par image, au début de HSYNC de cette ligne ; le compteur
    // de 52 lignes n'interrompt plus.
    b.asic_write(0x6800, 10 << 3 | 3);
    run(&mut b, 2 * FRAME);
    until(&mut b, top);
    b.int_ack();
    assert_eq!(raster_times(&mut b, FRAME), [(83, 46)]);
    // Reprogrammée dans l'image : plusieurs par image.
    let mut t = Vec::new();
    for _ in 0..FRAME {
        let at = (line(&b), b.scan.crtc.hcc);
        run(&mut b, 1);
        if b.raster_irq {
            t.push(at.0);
            assert_eq!(b.int_ack() & 6, 6);
            b.asic_write(0x6800, if at.0 == 83 { 20 << 3 } else { 10 << 3 | 3 });
        }
    }
    assert_eq!(t, [83, 160]);
    // Retour au compteur, resté calé sur l'image.
    b.asic_write(0x6800, 0);
    assert_eq!(raster_times(&mut b, FRAME).iter().map(|x| x.0).collect::<Vec<_>>(), [33, 85, 137, 189, 241, 293]);
}

#[test]
fn interrupt_vectors() {
    let mut b = bus();
    b.asic_write(0x6805, 0xA9);
    // Rien en attente : vecteur de la voie 0.
    assert_eq!(b.int_ack(), 0xAC);
    // Image d'abord, puis voies 2, 1, 0 ; bit 0 du registre à 1 : les voies de son restent demandées jusqu'à
    // l'écriture d'un 1 dans leur bit du registre d'état.
    b.raster_irq = true;
    b.dcsr = 0x70 | 5;
    assert!(b.irq());
    assert_eq!((b.int_ack(), b.dcsr), (0xAE, 0xF5));
    assert_eq!((b.int_ack(), b.dcsr), (0xA8, 0x75));
    assert_eq!(b.int_ack(), 0xA8);
    b.asic_write(0x6C0F, 0x10 | 5);
    assert_eq!((b.int_ack(), b.dcsr), (0xAA, 0x65));
    b.asic_write(0x6C0F, 0x20 | 5);
    assert_eq!((b.int_ack(), b.dcsr), (0xAC, 0x45));
    b.asic_write(0x6C0F, 0x40 | 2);
    assert_eq!((b.dcsr, b.irq()), (0x02, false));
    // Bit 0 à 0 : l'acquittement efface la demande servie.
    b.asic_write(0x6805, 0x50);
    b.dcsr = 0x70;
    assert_eq!([b.int_ack(), b.int_ack(), b.int_ack()], [0x50, 0x52, 0x54]);
    assert_eq!((b.dcsr, b.irq()), (0, false));
    // Le registre d'état se relit dans toute la zone 6C00-6C0F.
    b.dcsr = 0x23;
    assert_eq!((b.asic_read(0x6C00), b.asic_read(0x6C0F)), (0x23, 0x23));
}

#[test]
fn dma_sound() {
    let mut b = bus();
    let list: [u16; 9] = [0x0738, 0x080F, 0x1002, 0x2002, 0x0055, 0x4001, 0x4010, 0x4000, 0x4020];
    for (i, w) in list.iter().enumerate() {
        b.ram[0x8000 + 2 * i..][..2].copy_from_slice(&w.to_le_bytes());
    }
    // Voie 1 : adresse 8001 (le bit 0 est ignoré), diviseur 1 (une unité de pause : deux lignes).
    b.asic_write(0x6C04, 0x01);
    b.asic_write(0x6C05, 0x80);
    b.asic_write(0x6C06, 1);
    until(&mut b, |b| b.scan.crtc.hcc == 0);
    b.asic_write(0x6C0F, 2);
    let mut trace = Vec::new();
    for _ in 0..20 {
        b.ram[0x8008] = b.ram[0x8008].wrapping_add(1);
        run(&mut b, LINE);
        trace.push(((b.dma[1].addr - 0x8000) / 2, b.psg.read(0), b.dcsr));
    }
    let addr: Vec<u16> = trace.iter().map(|t| t.0).collect();
    // LOAD, LOAD, PAUSE 2 (4 lignes), REPEAT 2, puis trois fois LOAD-LOOP, INT, NOP, STOP.
    assert_eq!(addr, [1, 2, 3, 3, 3, 3, 3, 4, 5, 4, 5, 4, 5, 6, 7, 8, 9, 9, 9, 9]);
    assert_eq!((b.psg.read(7), b.psg.read(8)), (0x38, 0x0F));
    // La valeur chargée est celle lue en mémoire au moment de l'instruction.
    assert_eq!([trace[7].1, trace[8].1, trace[10].1, trace[12].1], [0, 0x55 + 9, 0x55 + 11, 0x55 + 13]);
    // INT : demande d'interruption de la voie 1 (bit 5) ; STOP : voie arrêtée.
    assert_eq!([trace[13].2, trace[14].2, trace[15].2, trace[16].2], [0x02, 0x22, 0x22, 0x20]);
    assert!(b.irq());
    assert_eq!(b.int_ack() & 7, 2);
    // Voies 0 et 2 ensemble, sans diviseur ; une voie arrêtée n'avance plus.
    b.ram[0x9000..0x9004].copy_from_slice(&[0x11, 0x01, 0x10, 0x40]);
    b.ram[0xA000..0xA004].copy_from_slice(&[0x22, 0x02, 0x10, 0x40]);
    for (a, v) in [(0x6C00, 0x00), (0x6C01, 0x90), (0x6C02, 0), (0x6C08, 0x00), (0x6C09, 0xA0), (0x6C0A, 0), (0x6C0F, 0x25)] {
        b.asic_write(a, v);
    }
    run(&mut b, 2 * LINE);
    assert_eq!((b.psg.read(1), b.psg.read(2), b.dcsr, b.dma[1].addr), (0x01, 0x22, 0x55, 0x8012));
    // Entrées analogiques : rien de branché.
    assert_eq!([b.asic_read(0x6808), b.asic_read(0x680B), b.asic_read(0x680D), b.asic_read(0x680F)], [0x3F, 0x3F, 0x00, 0x00]);
}

#[test]
fn split_and_scroll() {
    let mut b = bus();
    color(&mut b, 1, 0x0F0);
    color(&mut b, 2, 0xF00);
    color(&mut b, 3, 0x00F);
    color(&mut b, 16, 0xFFF);
    // Écran en C000 : une colonne d'encre 1 à gauche, les lignes 5 et 9 en encre 3 du 2e au 4e octet.
    for y in 0..200 {
        b.ram[at(y, 0)] = 0xF0;
    }
    for y in [5, 9] {
        b.ram[at(y, 1)..at(y, 4)].fill(0xFF);
    }
    // Second écran en 4000 (sous les registres) : tout en encre 2.
    b.ram[0x4000..0x8000].fill(0x0F);
    run(&mut b, 2 * FRAME);
    assert_eq!([px(&b, 0, 4), px(&b, 4, 4), px(&b, 4, 5), px(&b, 15, 9), px(&b, 16, 9)], [RED, BLACK, BLUE, BLUE, BLACK]);
    // Coupure à la ligne 87 : les suivantes viennent de la seconde adresse.
    b.asic_write(0x6801, 10 << 3 | 7);
    b.asic_write(0x6802, 0x10);
    b.asic_write(0x6803, 0x00);
    run(&mut b, FRAME);
    assert_eq!([px(&b, 0, 87), px(&b, 100, 87), px(&b, 0, 88), px(&b, 319, 88), px(&b, 319, 199), px(&b, 0, 0)], [RED, BLACK, GREEN, GREEN, GREEN, RED]);
    assert_eq!(b.ssa, 0x1000);
    b.asic_write(0x6801, 0);
    // Défilement fin horizontal de 4 pixels du mode 2 : deux pixels de bordure, puis l'image décalée.
    b.asic_write(0x6804, 0x04);
    run(&mut b, FRAME);
    assert_eq!([px(&b, 0, 0), px(&b, 1, 0), px(&b, 2, 0), px(&b, 5, 0), px(&b, 6, 0), px(&b, 4, 88)], [WHITE, WHITE, RED, RED, BLACK, RED]);
    assert_eq!([px(&b, 5, 5), px(&b, 6, 5), px(&b, 17, 5), px(&b, 18, 5)], [RED, BLUE, BLUE, BLACK]);
    // De 15 : pixels impairs, moyennés avec leurs voisins.
    b.asic_write(0x6804, 0x0F);
    run(&mut b, FRAME);
    assert_eq!([px(&b, 6, 0), px(&b, 7, 0), px(&b, 8, 0), px(&b, 11, 0), px(&b, 12, 0)], [WHITE, 0xFF7F_7FFF, RED, 0xFF00_007F, BLACK]);
    // Bordure étendue : le premier caractère (8 pixels) est caché.
    b.asic_write(0x6804, 0x84);
    run(&mut b, FRAME);
    assert_eq!([px(&b, 0, 0), px(&b, 5, 0), px(&b, 7, 0), px(&b, 8, 0), px(&b, 10, 5)], [WHITE, WHITE, WHITE, BLACK, BLUE]);
    // Défilement fin vertical de 3 lignes : la ligne 5 monte en 2, la ligne 9 (rangée suivante) en 6.
    b.asic_write(0x6804, 0x30);
    run(&mut b, FRAME);
    let blue: Vec<i32> = (0..16).filter(|&y| px(&b, 8, y) == BLUE).collect();
    assert_eq!(blue, [2, 6]);
}

#[test]
fn sprites() {
    let mut b = bus();
    for i in 1..16 {
        color(&mut b, 16 + i, i * 0x111);
    }
    let grey = |i: u32| 0xFF00_0000 | i * 0x11_1111;
    color(&mut b, 0, 0x0F0);
    color(&mut b, 16, 0x00F);
    // Sprite 3 : cadre de couleur 1, intérieur transparent sauf un point de couleur 9 ; valeurs sur 4 bits.
    for i in 0..16 {
        for (x, y) in [(i, 0), (i, 15), (0, i), (15, i)] {
            b.asic_write(0x4300 + y * 16 + x, 0xF1);
        }
    }
    b.asic_write(0x4300 + 5 * 16 + 2, 9);
    assert_eq!((b.asic_read(0x4300), b.asic_read(0x4311), b.asic_read(0x4352)), (1, 0, 9));
    let set = |b: &mut Bus, s: u16, x: i16, y: i16, mag: u8| {
        for (i, v) in [x as u8, (x >> 8) as u8, y as u8, (y >> 8) as u8, mag].into_iter().enumerate() {
            b.asic_write(0x6000 + s * 8 + i as u16, v);
        }
    };
    // Sans agrandissement : un point du sprite vaut un pixel du mode 2 ; à l'écran, 8 pixels de large.
    set(&mut b, 3, 32, 10, 0b0101);
    run(&mut b, 2 * FRAME);
    assert_eq!([px(&b, 15, 10), px(&b, 16, 10), px(&b, 23, 10), px(&b, 24, 10), px(&b, 16, 9), px(&b, 16, 25), px(&b, 16, 26)], [RED, grey(1), grey(1), RED, RED, grey(1), RED]);
    // Bord gauche et point isolé : moitié sprite, moitié fond.
    assert_eq!([px(&b, 16, 12), px(&b, 17, 12), px(&b, 17, 15)], [0xFF08_0888, RED, 0xFF4C_4CCC]);
    // Agrandi 2 fois en largeur, 4 fois en hauteur.
    set(&mut b, 3, 32, 10, 0b1011);
    run(&mut b, FRAME);
    assert_eq!([px(&b, 16, 18), px(&b, 17, 18), px(&b, 31, 73), px(&b, 32, 73), px(&b, 31, 74), px(&b, 18, 30), px(&b, 18, 34)], [grey(1), RED, grey(1), RED, RED, grey(9), RED]);
    // 4 fois en largeur ; agrandissement nul dans un sens : caché.
    set(&mut b, 3, 32, 10, 0b1101);
    run(&mut b, FRAME);
    assert_eq!([px(&b, 17, 12), px(&b, 18, 12), px(&b, 47, 12), px(&b, 48, 12), px(&b, 20, 15), px(&b, 21, 15), px(&b, 22, 15)], [grey(1), RED, grey(1), RED, grey(9), grey(9), RED]);
    set(&mut b, 3, 32, 10, 0b0100);
    run(&mut b, FRAME);
    assert_eq!(px(&b, 16, 10), RED);
    // Coordonnées négatives : coupé par les bords de l'affichage, jamais dans la bordure ; relecture étendue.
    set(&mut b, 3, -16, -8, 0b1010);
    assert_eq!([b.asic_read(0x6018), b.asic_read(0x6019), b.asic_read(0x601A), b.asic_read(0x601B)], [0xF0, 0xFF, 0xF8, 0xFF]);
    b.asic_write(0x6019, 0x02);
    b.asic_write(0x601B, 0xFE);
    assert_eq!([b.asic_read(0x6019), b.asic_read(0x601B), b.asic_read(0x601D)], [0x02, 0x00, 0x02]);
    set(&mut b, 3, -16, -8, 0b1010);
    run(&mut b, FRAME);
    assert_eq!([px(&b, -1, 0), px(&b, 0, 0), px(&b, 7, 0), px(&b, 7, 23), px(&b, 7, 24), px(&b, 0, -1)], [BLUE, RED, grey(1), grey(1), RED, BLUE]);
    set(&mut b, 3, 639 - 15, 199 - 15, 0b0101);
    run(&mut b, FRAME);
    assert_eq!([px(&b, 312, 199), px(&b, 319, 199), px(&b, 320, 199), px(&b, 319, 200)], [grey(1), grey(1), BLUE, BLUE]);
    // Priorité : le sprite 0 passe devant le 3, ses points transparents laissent voir le 3.
    for a in 0x4000..0x4100 {
        b.asic_write(a, if a & 1 == 0 { 5 } else { 0 });
    }
    set(&mut b, 3, 100, 50, 0b1001);
    set(&mut b, 0, 100, 50, 0b1001);
    run(&mut b, FRAME);
    assert_eq!([px(&b, 50, 50), px(&b, 51, 50), px(&b, 52, 51), px(&b, 53, 51)], [grey(5), grey(1), grey(5), RED]);
}

#[test]
fn keyboard_and_psg() {
    let mut b = bus();
    b.keys[9] = !0x15;
    b.keys[3] = !0x08;
    let read_line = |b: &mut Bus, line: u8| {
        for (p, v) in [(0xF700, 0x82), (0xF400, 14), (0xF600, 0xC0), (0xF600, 0x00), (0xF700, 0x92), (0xF600, 0x40 | line)] {
            b.port_out(p, v);
        }
        let v = b.port_in(0xF400);
        b.port_out(0xF700, 0x82);
        v
    };
    assert_eq!([read_line(&mut b, 9), read_line(&mut b, 3), read_line(&mut b, 6), read_line(&mut b, 12)], [!0x15, !0x08, 0xFF, 0xFF]);
    // Registre du générateur de son : sélection, écriture, relecture (bits inutilisés à 0).
    for (r, v, back) in [(7, 0x38, 0x38), (1, 0xFF, 0x0F), (8, 0xFF, 0x1F), (6, 0xFF, 0x1F), (0, 0xAB, 0xAB)] {
        for (p, x) in [(0xF400, r), (0xF600, 0xC0), (0xF600, 0x00), (0xF400, v), (0xF600, 0x80), (0xF600, 0x00)] {
            b.port_out(p, x);
        }
        assert_eq!(b.psg.read(r), back, "{r}");
    }
    // Bits du port C un par un (mot de commande à bit 7 nul).
    b.port_out(0xF700, 0x0F);
    b.port_out(0xF700, 0x0D);
    assert_eq!(b.port_in(0xF600), 0xC0);
    b.port_out(0xF700, 0x0E);
    assert_eq!(b.port_in(0xF600), 0x40);
}

/// La distance annoncée par l'avance à blanc est celle où l'interruption naît vraiment.
#[test]
fn interrupt_forecast() {
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut rnd = move |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 24) as u32 % n
    };
    let mut found = 0;
    for round in 0..300 {
        let mut b = bus();
        b.frame = Vec::new();
        let r = &mut b.scan.crtc.r;
        if round % 3 != 0 {
            (r[0], r[2], r[3]) = (20 + rnd(60) as u8, rnd(70) as u8, rnd(256) as u8);
            (r[4], r[5], r[7], r[9]) = (rnd(40) as u8, rnd(8) as u8, rnd(40) as u8, rnd(10) as u8);
        }
        if round % 2 == 0 {
            b.asic_write(0x6800, rnd(256) as u8);
        }
        // Listes de DMA au hasard (pauses, boucles, interruptions, arrêts).
        for i in (0x8000..0x8400).step_by(2) {
            let w: u16 = match rnd(8) {
                0 => 0x1000 | rnd(4) as u16,
                1 => 0x2000 | rnd(3) as u16,
                2 => 0x4000 | [0x01, 0x10, 0x20, 0x11][rnd(4) as usize],
                _ => rnd(0x1000) as u16,
            };
            b.ram[i..i + 2].copy_from_slice(&w.to_le_bytes());
        }
        for ch in 0..3u16 {
            b.asic_write(0x6C01 + 4 * ch, 0x80 + ch as u8);
            b.asic_write(0x6C02 + 4 * ch, rnd(3) as u8);
        }
        b.asic_write(0x6C0F, if round % 4 == 1 { rnd(8) as u8 } else { 0 });
        run(&mut b, rnd(30000) as u64);
        for _ in 0..40 {
            if b.irq() {
                b.int_ack();
                b.asic_write(0x6C0F, b.dcsr | 0x70);
                continue;
            }
            let d = b.irq_distance(300);
            for k in 1..=d {
                run(&mut b, 1);
                if k == 300 {
                    break;
                }
                assert_eq!(b.irq(), k == d, "essai {round} : interruption après {k} caractères, annoncée après {d}");
                if b.irq() {
                    found += 1;
                    break;
                }
            }
        }
    }
    assert!(found > 400, "{found}");
}
