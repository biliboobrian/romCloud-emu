//! Essais de la Game Gear et de la pagination Codemasters : petits programmes assemblés à la main.
use super::*;

/// Programme Z80 écrivant des octets dans des ports, puis arrêté (boucle sur place).
fn program(ports: &[(u8, u8)], tail: &[u8]) -> Vec<u8> {
    let mut rom = vec![0xF3, 0x31, 0xF0, 0xDF]; // DI ; LD SP,DFF0
    for &(p, v) in ports {
        rom.extend([0x3E, v, 0xD3, p]); // LD A,v ; OUT (p),A
    }
    rom.extend(tail);
    rom.extend([0x18, 0xFE]); // JR $
    rom.resize(0x8000, 0);
    rom
}

fn run(rom: Vec<u8>, gg: bool, buttons: u32) -> Box<MasterSystem> {
    let mut m = MasterSystem::with(rom, None, gg).unwrap();
    m.set_verify(true);
    for _ in 0..3 {
        m.run_frame(buttons);
    }
    assert_eq!(m.mismatches, 0, "{:?}", m.log);
    m
}

/// Couleur de fond 12 bits : écriture par paires, et fenêtre de 160 × 144.
#[test]
fn gg_color() {
    let set = [(0xBF, 0x20), (0xBF, 0xC0), (0xBE, 0x5A), (0xBE, 0x0C), (0xBF, 0x00), (0xBF, 0x87)];
    let m = run(program(&set, &[]), true, 0);
    assert_eq!((m.info().width, m.info().height, m.frame().len()), (160, 144, 160 * 144));
    // Couleur 16 (bordure) : rouge A, vert 5, bleu C.
    assert!(m.frame().iter().all(|&p| p == 0xFFCC_55AA), "{:08X}", m.frame()[0]);
    // Octet pair seul : en attente, la couleur ne change pas.
    let m = run(program(&[(0xBF, 0x20), (0xBF, 0xC0), (0xBE, 0x5A)], &[]), true, 0);
    assert_eq!(m.frame()[0], 0xFF00_0000);
}

/// Start : port 0, bit 7 (à 0 enfoncé), jamais de NMI.
#[test]
fn gg_start() {
    // IN A,(0) ; LD (C000),A
    let tail = [0xDB, 0x00, 0x32, 0x00, 0xC0];
    assert_eq!(run(program(&[], &tail), true, 0).bus.ram[0], 0xC0);
    let m = run(program(&[], &tail), true, 0x40);
    assert_eq!((m.bus.ram[0], m.z80.sp), (0x40, 0xDFF0));
}

/// Son stéréo : voie 0 à gauche seulement, puis à droite seulement.
#[test]
fn gg_stereo() {
    for (pan, left) in [(0x10, true), (0x01, false)] {
        let mut m = run(program(&[(0x06, pan), (0x7F, 0x80), (0x7F, 0x10), (0x7F, 0x90)], &[]), true, 0);
        let mut v = Vec::new();
        m.take_audio(&mut v);
        let level = |k: usize| v.iter().skip(k).step_by(2).map(|x| x.unsigned_abs() as u32).sum::<u32>();
        assert!(level(1 - left as usize) > 1_000_000 && level(left as usize) == 0, "{pan:02X} {} {}", level(0), level(1));
    }
}

/// Pagination Codemasters : en-tête reconnu, banques par écriture en 0000, 4000, 8000 ; FFFC-FFFF est de la RAM.
#[test]
fn codemasters() {
    let mut tail = vec![];
    for (slot, bank) in [(0x40u8, 3u8), (0x80, 2)] {
        // LD A,banque ; LD (slot00),A ; LD A,(slot10) ; LD (C0slot),A
        tail.extend([0x3E, bank, 0x32, 0x00, slot, 0x3A, 0x10, slot, 0x32, slot, 0xC0]);
    }
    tail.extend([0x3E, 1, 0x32, 0xFE, 0xFF]); // LD (FFFE),1 : ne change pas la banque
    tail.extend([0x3A, 0x10, 0x40, 0x32, 0x01, 0xC0]);
    let mut rom = program(&[], &tail);
    rom.resize(0x10000, 0);
    for b in 1..4 {
        rom[b * 0x4000 + 0x10] = 0xB0 + b as u8;
    }
    rom[0x7FE6..0x7FEA].copy_from_slice(&[0x34, 0x12, 0xCC, 0xED]);
    let m = run(rom, false, 0);
    assert!(m.bus.codemasters);
    assert_eq!((m.bus.ram[0x40], m.bus.ram[0x80], m.bus.ram[1]), (0xB3, 0xB2, 0xB3));
}
