//! Tables du manuel « 900/L1 CPU » de Toshiba (annexe B, listes 1 à 10 ; 900/H et 900/L1 : même jeu, mêmes
//! durées), retranscrites à part du décodeur : codes, tailles, drapeaux (SZHVNC), états. Essais seulement.
use super::sem::*;
use super::tests::{Flat, Rng};
use super::tlcs900;

/// Préfixe : `r` C8+zz+r, `s` 80+zz+mem, `d` B0+mem, `.` aucun. Puis octet de code (`+n` : n valeurs prises
/// au hasard), opérandes (`#` de la taille, `1`, `2`, `3` octets), tailles, drapeaux, états par taille.
/// Drapeaux : - inchangé, 0, 1, * modifié selon le résultat, X indéfini, V débordement, P parité.
const LIST: &str = "
LD R,r        r 88+8  -  BWL ------ 2 2 2
LD r,R        r 98+8  -  BWL ------ 2 2 2
LD r,#3       r A8+8  -  BWL ------ 2 2 2
LD R,#        . 20+8  #  B   ------ 2
LDW R,#       . 30+8  2  B   ------ 3
LDL R,#       . 40+8  4  B   ------ 5
LD r,#        r 03    #  BWL ------ 3 4 6
LD R,(mem)    s 20+8  -  BWL ------ 4 4 6
LD (mem),R    d 40+8  -  B   ------ 4
LDW (mem),R   d 50+8  -  B   ------ 4
LDL (mem),R   d 60+8  -  B   ------ 6
LD (#8),#     . 08    2  B   ------ 5
LDW (#8),#    . 0A    3  B   ------ 6
LD (mem),#    d 00    1  B   ------ 5
LDW (mem),#   d 02    2  B   ------ 6
LD (#16),(m)  s 19    2  BW  ------ 8 8
LD (m),(#16)  d 14    2  B   ------ 8
LDW (m),(#16) d 16    2  B   ------ 8
PUSH F        . 18    -  B   ------ 3
PUSH A        . 14    -  B   ------ 3
PUSH R        . 28+8  -  B   ------ 3
PUSH XR       . 38+8  -  B   ------ 5
PUSH r        r 04    -  BWL ------ 4 4 6
PUSH #        . 09    1  B   ------ 4
PUSHW #       . 0B    2  B   ------ 5
PUSH (mem)    s 04    -  BW  ------ 6 6
POP F         . 19    -  B   ****** 4
POP A         . 15    -  B   ------ 4
POP R         . 48+8  -  B   ------ 4
POP XR        . 58+8  -  B   ------ 6
POP r         r 05    -  BWL ------ 5 5 7
POP (mem)     d 04    -  B   ------ 7
POPW (mem)    d 06    -  B   ------ 7
LDA R,mem     d 20+8  -  B   ------ 4
LDAL R,mem    d 30+8  -  B   ------ 4
EX F,F'       . 16    -  B   ****** 2
EX R,r        r B8+8  -  BW  ------ 3 3
EX (mem),R    s 30+8  -  BW  ------ 6 6
MIRR r        r 16    -  -W  ------ 3
ADD R,r       r 80+8  -  BWL ***V0* 2 2 2
ADD r,#       r C8    #  BWL ***V0* 3 4 6
ADD R,(mem)   s 80+8  -  BWL ***V0* 4 4 6
ADD (mem),R   s 88+8  -  BWL ***V0* 6 6 10
ADD (mem),#   s 38    #  BW  ***V0* 7 8
ADC R,r       r 90+8  -  BWL ***V0* 2 2 2
ADC r,#       r C9    #  BWL ***V0* 3 4 6
ADC R,(mem)   s 90+8  -  BWL ***V0* 4 4 6
ADC (mem),R   s 98+8  -  BWL ***V0* 6 6 10
ADC (mem),#   s 39    #  BW  ***V0* 7 8
SUB R,r       r A0+8  -  BWL ***V1* 2 2 2
SUB r,#       r CA    #  BWL ***V1* 3 4 6
SUB R,(mem)   s A0+8  -  BWL ***V1* 4 4 6
SUB (mem),R   s A8+8  -  BWL ***V1* 6 6 10
SUB (mem),#   s 3A    #  BW  ***V1* 7 8
SBC R,r       r B0+8  -  BWL ***V1* 2 2 2
SBC r,#       r CB    #  BWL ***V1* 3 4 6
SBC R,(mem)   s B0+8  -  BWL ***V1* 4 4 6
SBC (mem),R   s B8+8  -  BWL ***V1* 6 6 10
SBC (mem),#   s 3B    #  BW  ***V1* 7 8
CP R,r        r F0+8  -  BWL ***V1* 2 2 2
CP r,#3       r D8+8  -  BW  ***V1* 2 2
CP r,#        r CF    #  BWL ***V1* 3 4 6
CP R,(mem)    s F0+8  -  BWL ***V1* 4 4 6
CP (mem),R    s F8+8  -  BWL ***V1* 6 6 6
CP (mem),#    s 3F    #  BW  ***V1* 6 6
INC #3,r      r 60+8  -  B   ***V0- 2
INCW #3,r     r 60+8  -  -WL ------ 2 2
INC #3,(mem)  s 60+8  -  BW  ***V0- 6 6
DEC #3,r      r 68+8  -  B   ***V1- 2
DECW #3,r     r 68+8  -  -WL ------ 2 2
DEC #3,(mem)  s 68+8  -  BW  ***V1- 6 6
NEG r         r 07    -  BW  ***V1* 2 2
EXTZ r        r 12    -  -WL ------ 3 3
EXTS r        r 13    -  -WL ------ 3 3
DAA r         r 10    -  B   ***P-* 6
PAA r         r 14    -  -WL ------ 4 4
MUL RR,r      r 40+8  -  BW  ------ 11 14
MUL rr,#      r 08    #  BW  ------ 12 15
MUL RR,(mem)  s 40+8  -  BW  ------ 13 16
MULS RR,r     r 48+8  -  BW  ------ 9 12
MULS rr,#     r 09    #  BW  ------ 10 13
MULS RR,(mem) s 48+8  -  BW  ------ 11 14
DIV RR,r      r 50+8  -  BW  ---V-- 15 23
DIV rr,#      r 0A    #  BW  ---V-- 15 23
DIV RR,(mem)  s 50+8  -  BW  ---V-- 16 24
DIVS RR,r     r 58+8  -  BW  ---V-- 18 26
DIVS rr,#     r 0B    #  BW  ---V-- 18 26
DIVS RR,(mem) s 58+8  -  BW  ---V-- 19 27
MULA rr       r 19    -  -W  **-V-- 19
MINC1 #,r     r 38    2  -W  ------ 5
MINC2 #,r     r 39    2  -W  ------ 5
MINC4 #,r     r 3A    2  -W  ------ 5
MDEC1 #,r     r 3C    2  -W  ------ 4
MDEC2 #,r     r 3D    2  -W  ------ 4
MDEC4 #,r     r 3E    2  -W  ------ 4
AND R,r       r C0+8  -  BWL **1P00 2 2 2
AND r,#       r CC    #  BWL **1P00 3 4 6
AND R,(mem)   s C0+8  -  BWL **1P00 4 4 6
AND (mem),R   s C8+8  -  BWL **1P00 6 6 10
AND (mem),#   s 3C    #  BW  **1P00 7 8
OR R,r        r E0+8  -  BWL **0P00 2 2 2
OR r,#        r CE    #  BWL **0P00 3 4 6
OR R,(mem)    s E0+8  -  BWL **0P00 4 4 6
OR (mem),R    s E8+8  -  BWL **0P00 6 6 10
OR (mem),#    s 3E    #  BW  **0P00 7 8
XOR R,r       r D0+8  -  BWL **0P00 2 2 2
XOR r,#       r CD    #  BWL **0P00 3 4 6
XOR R,(mem)   s D0+8  -  BWL **0P00 4 4 6
XOR (mem),R   s D8+8  -  BWL **0P00 6 6 10
XOR (mem),#   s 3D    #  BW  **0P00 7 8
CPL r         r 06    -  BW  --1-1- 2 2
LDCF #4,r     r 23    1  BW  -----* 3 3
LDCF A,r      r 2B    -  BW  -----* 3 3
LDCF #3,(mem) d 98+8  -  B   -----* 6
LDCF A,(mem)  d 2B    -  B   -----* 6
STCF #4,r     r 24    1  BW  ------ 3 3
STCF A,r      r 2C    -  BW  ------ 3 3
STCF #3,(mem) d A0+8  -  B   ------ 7
STCF A,(mem)  d 2C    -  B   ------ 7
ANDCF #4,r    r 20    1  BW  -----* 3 3
ANDCF A,r     r 28    -  BW  -----* 3 3
ANDCF #3,(m)  d 80+8  -  B   -----* 6
ANDCF A,(mem) d 28    -  B   -----* 6
ORCF #4,r     r 21    1  BW  -----* 3 3
ORCF A,r      r 29    -  BW  -----* 3 3
ORCF #3,(mem) d 88+8  -  B   -----* 6
ORCF A,(mem)  d 29    -  B   -----* 6
XORCF #4,r    r 22    1  BW  -----* 3 3
XORCF A,r     r 2A    -  BW  -----* 3 3
XORCF #3,(m)  d 90+8  -  B   -----* 6
XORCF A,(mem) d 2A    -  B   -----* 6
RCF           . 10    -  B   --0-00 2
SCF           . 11    -  B   --0-01 2
CCF           . 12    -  B   --X-0* 2
ZCF           . 13    -  B   --X-0* 2
BIT #4,r      r 33    1  BW  X*1X0- 3 3
BIT #3,(mem)  d C8+8  -  B   X*1X0- 6
RES #4,r      r 30    1  BW  ------ 3 3
RES #3,(mem)  d B0+8  -  B   ------ 7
SET #4,r      r 31    1  BW  ------ 3 3
SET #3,(mem)  d B8+8  -  B   ------ 7
CHG #4,r      r 32    1  BW  ------ 3 3
CHG #3,(mem)  d C0+8  -  B   ------ 7
TSET #4,r     r 34    1  BW  X*1X0- 4 4
TSET #3,(mem) d A8+8  -  B   X*1X0- 7
BS1F A,r      r 0E    -  -W  ---V-- 3
BS1B A,r      r 0F    -  -W  ---V-- 3
NOP           . 00    -  B   ------ 2
PUSH SR       . 02    -  B   ------ 3
POP SR        . 03    -  B   ****** 4
LDC cr,r      r 2E    c  BWL ------ 3 3 3
LDC r,cr      r 2F    c  BWL ------ 3 3 3
LDX (#8),#    . F7    5  B   ------ 8
LINK r,d16    r 0C    2  --L ------ 8
UNLK r        r 0D    -  --L ------ 7
LDF #3        . 17    1  B   ------ 2
INCF          . 0C    -  B   ------ 2
DECF          . 0D    -  B   ------ 2
SCC cc,r      r 70+16 -  BW  ------ 2 2
RLC #4,r      r E8    n  BWL **0P0* 3 3 3
RRC #4,r      r E9    n  BWL **0P0* 3 3 3
RL #4,r       r EA    n  BWL **0P0* 3 3 3
RR #4,r       r EB    n  BWL **0P0* 3 3 3
SLA #4,r      r EC    n  BWL **0P0* 3 3 3
SRA #4,r      r ED    n  BWL **0P0* 3 3 3
SLL #4,r      r EE    n  BWL **0P0* 3 3 3
SRL #4,r      r EF    n  BWL **0P0* 3 3 3
RLC A,r       r F8    a  BWL **0P0* 3 3 3
RRC A,r       r F9    a  BWL **0P0* 3 3 3
RL A,r        r FA    a  BWL **0P0* 3 3 3
RR A,r        r FB    a  BWL **0P0* 3 3 3
SLA A,r       r FC    a  BWL **0P0* 3 3 3
SRA A,r       r FD    a  BWL **0P0* 3 3 3
SLL A,r       r FE    a  BWL **0P0* 3 3 3
SRL A,r       r FF    a  BWL **0P0* 3 3 3
RLC (mem)     s 78    -  BW  **0P0* 6 6
RRC (mem)     s 79    -  BW  **0P0* 6 6
RL (mem)      s 7A    -  BW  **0P0* 6 6
RR (mem)      s 7B    -  BW  **0P0* 6 6
SLA (mem)     s 7C    -  BW  **0P0* 6 6
SRA (mem)     s 7D    -  BW  **0P0* 6 6
SLL (mem)     s 7E    -  BW  **0P0* 6 6
SRL (mem)     s 7F    -  BW  **0P0* 6 6
RLD A,(mem)   s 06    -  B   **0P0- 14
RRD A,(mem)   s 07    -  B   **0P0- 14
EI #3         . 06    e  B   ------ 3
DI            . 06    7  B   ------ 4
HALT          . 05    -  B   ------ 6
";

/// Modes d'adressage (liste 10) : (octets après le premier, états ajoutés). `i` : case du premier octet.
fn mem(rng: &mut Rng, base: u8, i: u32) -> (Vec<u8>, u32) {
    let reg32 = |rng: &mut Rng| [0xE0u8, 0xE4, 0xE8, 0xEC, 0xF0, 0xF4, 0xF8, 0xFC, 0x00, 0x14, 0x28, 0x3C, 0xD4][rng.next() as usize % 13];
    let r = rng.next() as u8 & 7;
    let b = |rng: &mut Rng| rng.next() as u8;
    // Les modes (n) à (R+) : 40 plus haut que (R).
    let hi = base.wrapping_add(0x40);
    match i {
        0 => (vec![base + r], 0),
        1 => (vec![base + 8 + r, b(rng)], 1),
        2 => (vec![hi, b(rng)], 1),
        3 => (vec![hi + 1, b(rng), b(rng)], 2),
        4 => (vec![hi + 2, b(rng), b(rng), b(rng)], 3),
        5 => (vec![hi + 3, reg32(rng)], 1),
        6 => (vec![hi + 3, reg32(rng) + 1, b(rng), b(rng)], 3),
        7 => (vec![hi + 3, 3, reg32(rng), reg32(rng) + (rng.next() as u8 & 3)], 3),
        8 => (vec![hi + 3, 7, reg32(rng), reg32(rng) + (rng.next() as u8 & 2)], 3),
        9 => (vec![hi + 4, reg32(rng) + (rng.next() % 3) as u8], 1),
        _ => (vec![hi + 5, reg32(rng) + (rng.next() % 3) as u8], 1),
    }
}

#[test]
fn manual_lists() {
    let mut rng = Rng(0xA5A5_1234_5678_9ABC);
    let mut bus = Flat::new();
    let (mut rows, mut cases, mut bad) = (0, 0, 0);
    for line in LIST.lines().filter(|l| !l.trim().is_empty()) {
        let name = &line[..14];
        let f: Vec<&str> = line[14..].split_whitespace().collect();
        let (prefix, code, operand, sizes, flags) = (f[0], f[1], f[2], f[3], f[4]);
        let states: Vec<u32> = f[5..].iter().map(|s| s.parse().unwrap()).collect();
        let (first, count) = code.split_once('+').map_or((code, 1), |(a, n)| (a, n.parse::<u32>().unwrap()));
        let first = u8::from_str_radix(first, 16).unwrap();
        rows += 1;
        for (k, sz) in sizes.chars().filter(|&c| c != '-').enumerate() {
            let z = "BWL".find(sz).unwrap() as u32;
            for try_ in 0..60u32 {
                let mut op = Vec::new();
                let mut extra = 0;
                match prefix {
                    "r" if try_ % 2 == 0 => op.push(0xC8 + 16 * z as u8 + (rng.next() as u8 & 7)),
                    "r" => {
                        op.push(0xC7 + 16 * z as u8);
                        op.push([0xE0u8, 0xF4, 0xD8, 0x3C, 0x04][rng.next() as usize % 5]);
                        extra = 1;
                    }
                    "s" | "d" => {
                        let base = if prefix == "s" { 0x80 + 16 * z as u8 } else { 0xB0 };
                        let (m, e) = mem(&mut rng, base, try_ % 11);
                        op.extend(m);
                        extra = e;
                    }
                    _ => {}
                }
                op.push(first + (rng.next() % count) as u8);
                let mut st = super::tests::random_state(&mut rng);
                let mut want = states[k] + extra;
                match operand {
                    "-" => {}
                    "#" => (0..1 << z).for_each(|_| op.push(rng.next() as u8)),
                    "c" => op.push([0x22, 0x20, 0x00][z as usize] + 4 * (rng.next() as u8 & 3)),
                    "e" => op.push(rng.next() as u8 % 7),
                    "7" => op.push(7),
                    "n" => {
                        let n = rng.next() as u8 & 15;
                        op.push(n);
                        want += (if n == 0 { 16 } else { n as u32 }) / 4;
                    }
                    "a" => {
                        let n = st.r[st.r[RFP] as usize * 4] & 15;
                        want += (if n == 0 { 16 } else { n }) / 4;
                    }
                    n => (0..n.parse().unwrap()).for_each(|_| op.push(rng.next() as u8)),
                }
                // Zone sans matériel : les durées sont celles du manuel seul. Données loin du programme.
                st.pc = 0x12_0000;
                for r in &mut st.r[..20] {
                    if (*r & 0xFF_FF00) == 0x12_0000 {
                        *r ^= 0x80_0000;
                    }
                }
                for (i, &b) in op.iter().enumerate() {
                    bus.set(st.pc + i as u32, b);
                }
                let before = st.f();
                let start = st.pc;
                let cycles = Interp::step(&mut st, &mut bus, 0, &mut Fetch::default());
                bus.clear();
                cases += 1;
                let after = st.f();
                let mut why = String::new();
                if st.pc != start + op.len() as u32 {
                    why = format!("longueur {} au lieu de {}", st.pc.wrapping_sub(start), op.len());
                }
                if cycles != 2 * want {
                    why = format!("{} états au lieu de {want}", cycles as f32 / 2.0);
                }
                for (c, bit) in flags.chars().zip([7, 6, 4, 2, 1, 0]) {
                    let (b, a) = (before >> bit & 1, after >> bit & 1);
                    if (c == '-' && a != b) || (c == '0' && a != 0) || (c == '1' && a != 1) {
                        why = format!("drapeau {bit} ({c}) : {b} puis {a}");
                    }
                }
                if !why.is_empty() {
                    bad += 1;
                    if bad < 20 {
                        println!("{name} {sz} {op:02X?} : {why}");
                    }
                }
            }
        }
    }
    println!("{rows} lignes du manuel, {cases} cas, {bad} différents");
    assert_eq!(bad, 0);
}

/// Sauts, appels, retours (liste 9) et blocs (liste 2) : codes, destination, états pris ou non.
#[test]
fn manual_jumps() {
    let cond = |cc: u32, f: u32| -> bool {
        let (s, z, v, c) = (f >> 7 & 1 != 0, f >> 6 & 1 != 0, f >> 2 & 1 != 0, f & 1 != 0);
        // Table des conditions du manuel : F, LT, LE, ULE, PE/OV, MI, Z, C, T, GE, GT, UGT, PO/NOV, PL, NZ, NC.
        [false, s != v, z || s != v, c || z, v, s, z, c, true, s == v, !(z || s != v), !(c || z), !v, !s, !z, !c][cc as usize]
    };
    let mut rng = Rng(0x1357_9BDF_2468_ACE1);
    let mut bus = Flat::new();
    let mut n = 0;
    for k in 0..12_000u32 {
        let cc = rng.next() & 15;
        let mut st = super::tests::random_state(&mut rng);
        st.pc = 0x12_0000;
        st.r[XSP] = 0x10_2000;
        let ix = 0x15_0000 + (rng.next() & 0xFFFF);
        st.r[XIX] = ix;
        let (f, sp) = (st.f(), st.r[XSP]);
        let d8 = rng.next() as u8;
        let d16 = rng.next() as u16;
        let [l, h] = d16.to_le_bytes();
        bus.write(sp, 0x34_5678, 4);
        let yes = cond(cc, f);
        let pc = st.pc;
        // (code, destination, pile, états, adresse rangée)
        let (op, to, dsp, states): (Vec<u8>, u32, i32, u32) = match k % 12 {
            0 => (vec![0x1A, l, h], d16 as u32, 0, 5),
            1 => (vec![0x1B, l, h, 0x15], 0x15_0000 | d16 as u32, 0, 6),
            2 => (vec![0x60 + cc as u8, d8], if yes { (pc + 2).wrapping_add(d8 as i8 as u32) } else { pc + 2 }, 0, if yes { 5 } else { 2 }),
            3 => (vec![0x70 + cc as u8, l, h], if yes { (pc + 3).wrapping_add(d16 as i16 as u32) } else { pc + 3 }, 0, if yes { 5 } else { 2 }),
            4 => (vec![0xB4, 0xD0 + cc as u8], if yes { ix } else { pc + 2 }, 0, if yes { 7 } else { 4 }),
            5 => (vec![0x1C, l, h], d16 as u32, -4, 9),
            6 => (vec![0x1D, l, h, 0x15], 0x15_0000 | d16 as u32, -4, 10),
            7 => (vec![0x1E, l, h], (pc + 3).wrapping_add(d16 as i16 as u32), -4, 10),
            8 => (vec![0xB4, 0xE0 + cc as u8], if yes { ix } else { pc + 2 }, if yes { -4 } else { 0 }, if yes { 12 } else { 4 }),
            9 => (vec![0x0E], 0x34_5678, 4, 9),
            10 => (vec![0xB0, 0xF0 + cc as u8], if yes { 0x34_5678 } else { pc + 2 }, if yes { 4 } else { 0 }, if yes { 12 } else { 4 }),
            _ => (vec![0x0F, l, h], 0x34_5678, 4 + d16 as i16 as i32, 11),
        };
        for (i, &b) in op.iter().enumerate() {
            bus.set(pc + i as u32, b);
        }
        let len = op.len() as u32;
        let cycles = Interp::step(&mut st, &mut bus, 0, &mut Fetch::default());
        assert_eq!((st.pc, st.r[XSP], cycles, st.f()), (to & 0xFF_FFFF, sp.wrapping_add(dsp as u32), 2 * states, f), "{op:02X?} cc {cc} F {f:02X}");
        if dsp == -4 {
            assert_eq!(bus.read(sp - 4, 4), pc + len);
        }
        bus.clear();
        n += 1;
    }
    // DJNZ : 6 états (saut) ou 4.
    for (v, states, to) in [(5u32, 6, 0x12_0013), (1, 4, 0x12_0003)] {
        let mut st = State { pc: 0x12_0000, ..State::default() };
        st.r[1] = v << 8;
        for (i, b) in [0xCA, 0x1C, 0x10].into_iter().enumerate() {
            bus.set(0x12_0000 + i as u32, b);
        }
        let c = Interp::step(&mut st, &mut bus, 0, &mut Fetch::default());
        assert_eq!((st.pc, c, st.r[1] >> 8), (to, 2 * states, v - 1));
        bus.clear();
    }
    // LDIR, LDDR : 7n + 1 ; CPIR, CPDR : 6n + 1 ; formes simples 8 et 6.
    for (code, per, one) in [(0x11u8, 7, false), (0x13, 7, false), (0x15, 6, false), (0x17, 6, false), (0x10, 8, true), (0x12, 8, true), (0x14, 6, true), (0x16, 6, true)] {
        for count in [1u32, 2, 37, 300] {
            let mut st = State { pc: 0x12_0000, ..State::default() };
            (st.r[0], st.r[1], st.r[2], st.r[3]) = (0xEE, count, 0x10_4000, 0x10_8000);
            bus.set(0x12_0000, 0x83);
            bus.set(0x12_0001, code);
            let mut c = Interp::step(&mut st, &mut bus, 0, &mut Fetch::default());
            while st.pc == 0x12_0000 {
                c += Interp::step(&mut st, &mut bus, 0, &mut Fetch::default());
            }
            let want = if one { per } else { per * count + 1 };
            assert_eq!(c, 2 * want, "{code:02X} {count}");
            assert_eq!(st.r[1], if one { count - 1 } else { 0 });
            bus.clear();
        }
    }
    // SWI : 19 états, PC et SR empilés, vecteur FFFF00 + 4n. RETI : 12.
    for k in 0..8 {
        let mut st = super::tests::random_state(&mut rng);
        st.pc = 0x12_0000;
        st.r[XSP] = 0x10_2000;
        let sr = st.sr();
        bus.write(0xFF_FF00 + 4 * k, 0x13_3344 + k, 4);
        bus.set(0x12_0000, 0xF8 + k as u8);
        bus.set(0x13_3344 + k, 0x07);
        let c = Interp::step(&mut st, &mut bus, 0, &mut Fetch::default());
        assert_eq!((st.pc, c, bus.read(0x10_1FFA, 2), bus.read(0x10_1FFC, 4)), (0x13_3344 + k, 38, sr, 0x12_0001));
        st.set_sr(0);
        let c = Interp::step(&mut st, &mut bus, 0, &mut Fetch::default());
        assert_eq!((st.pc, c, st.sr(), st.r[XSP]), (0x12_0001, 24, sr, 0x10_2000));
        bus.clear();
    }
    println!("{n} sauts, appels et retours conformes au manuel");
}

/// Divisions : quotient, reste et V d'après le manuel (V : division par zéro ou quotient trop grand).
#[test]
fn division() {
    let mut rng = Rng(0x0BAD_CAFE_1234_5678);
    let mut st = State::default();
    let mut over = 0;
    for k in 0..400_000u32 {
        let b = (rng.next() & 0xFFFF) >> (rng.next() % 16);
        let a = rng.next() >> (rng.next() % 32);
        let (r, q, rem, fits) = match k % 4 {
            0 => {
                let (a, b) = (a & 0xFFFF, b & 0xFF);
                if b == 0 {
                    continue;
                }
                (tlcs900::call(tlcs900::C_DIV8, &mut st, a, b), a / b & 0xFF, a % b, a / b < 256)
            }
            1 => {
                if b == 0 {
                    continue;
                }
                (tlcs900::call(tlcs900::C_DIV16, &mut st, a, b), a / b & 0xFFFF, a % b, a / b < 65536)
            }
            2 => {
                let (x, y) = (a as i16 as i32, b as i8 as i32);
                if y == 0 {
                    continue;
                }
                (tlcs900::call(tlcs900::C_DIVS8, &mut st, a & 0xFFFF, b & 0xFF), (x / y) as u32 & 0xFF, (x % y) as u32 & 0xFF, (-128..128).contains(&(x / y)))
            }
            _ => {
                let (x, y) = (a as i32 as i64, b as i16 as i64);
                if y == 0 {
                    continue;
                }
                (tlcs900::call(tlcs900::C_DIVS16, &mut st, a, b), (x / y) as u32 & 0xFFFF, (x % y) as u32 & 0xFFFF, (-32768..32768).contains(&(x / y)))
            }
        };
        let bits = 8 + 8 * (k & 1);
        assert_eq!((r, st.r[VF] == 0), (q | rem << bits, fits), "cas {k} {a:X} {b:X}");
        over += !fits as u32;
    }
    for f in [tlcs900::C_DIV8, tlcs900::C_DIV16, tlcs900::C_DIVS8, tlcs900::C_DIVS16] {
        st.r[VF] = 0;
        tlcs900::call(f, &mut st, 0x1234, 0);
        assert_eq!(st.r[VF], 1);
    }
    println!("divisions conformes ({over} débordements)");
}

/// Exemples du manuel, ou construits d’après ses descriptions.
#[test]
fn manual_examples() {
    const BC: usize = 1;
    const DE: usize = 2;
    const HL: usize = 3;
    const IX: usize = 16;
    const IY: usize = 17;
    const IZ: usize = 18;
    let mut n = 0;
    // (code, registres avant, mémoire avant (adresse, octets), registres après, mémoire après, C attendu)
    type Case = (&'static [u8], &'static [(usize, u32)], &'static [(u32, u32)], &'static [(usize, u32)], &'static [(u32, u32)]);
    let cases: &[Case] = &[
        // ADC HL,IX ; ADD HL,IX ; AND HL,IX ; CP, OR, SBC, SUB, XOR HL,IX
        (&[0xDC, 0x93], &[(HL, 0x2000), (IX, 0x3456), (CF, 1)], &[], &[(HL, 0x5457)], &[]),
        (&[0xDC, 0x83], &[(HL, 0x2000), (IX, 0x3456)], &[], &[(HL, 0x5456)], &[]),
        (&[0xDC, 0xC3], &[(HL, 0x7350), (IX, 0x3456)], &[], &[(HL, 0x3050)], &[]),
        (&[0xDC, 0xE3], &[(HL, 0x7350), (IX, 0x3456)], &[], &[(HL, 0x7756)], &[]),
        (&[0xDC, 0xB3], &[(HL, 0x7654), (IX, 0x5000), (CF, 1)], &[], &[(HL, 0x2653)], &[]),
        (&[0xDC, 0xA3], &[(HL, 0x7654), (IX, 0x5000)], &[], &[(HL, 0x2654)], &[]),
        (&[0xDC, 0xD3], &[(HL, 0x7350), (IX, 0x3456)], &[], &[(HL, 0x4706)], &[]),
        // ANDCF 6,(100H) : 01000000b et C = 1 donnent 1
        (&[0xF1, 0x00, 0x01, 0x86], &[(CF, 1)], &[(0x100, 0x40)], &[(CF, 1)], &[(0x100, 0x40)]),
        // BS1B A,IX ; BS1F A,IX avec IX = 1200H
        (&[0xDC, 0x0F], &[(IX, 0x1200)], &[], &[(0, 0x0C)], &[]),
        (&[0xDC, 0x0E], &[(IX, 0x1200)], &[], &[(0, 0x09)], &[]),
        // CPI A,(XIX+) : XIX = 123457H, BC = 01FFH
        (&[0x84, 0x14], &[(IX, 0x12_3456), (BC, 0x200)], &[], &[(IX, 0x12_3457), (BC, 0x1FF)], &[]),
        // DAA : 59H + 13H = 6CH, ajusté en 72H
        (&[0xC9, 0x10], &[(0, 0x6C)], &[], &[(0, 0x72)], &[]),
        // EX A,B
        (&[0xCA, 0xB9], &[(0, 0x12), (BC, 0x3400)], &[], &[(0, 0x34), (BC, 0x1200)], &[]),
        // EXTS HL ; EXTZ HL
        (&[0xDB, 0x13], &[(HL, 0x6789)], &[], &[(HL, 0xFF89)], &[]),
        (&[0xDB, 0x12], &[(HL, 0x6789)], &[], &[(HL, 0x0089)], &[]),
        // MIRR HL : 0001 0010 0011 0100b devient 0010 1100 0100 1000b
        (&[0xDB, 0x16], &[(HL, 0x1234)], &[], &[(HL, 0x2C48)], &[]),
        // MINC1 8,IX : 1206H, 1207H, 1200H
        (&[0xDC, 0x38, 0x07, 0x00], &[(IX, 0x1206)], &[], &[(IX, 0x1207)], &[]),
        (&[0xDC, 0x38, 0x07, 0x00], &[(IX, 0x1207)], &[], &[(IX, 0x1200)], &[]),
        // MDEC1 8,IX : 1201H, 1200H, 1207H
        (&[0xDC, 0x3C, 0x07, 0x00], &[(IX, 0x1201)], &[], &[(IX, 0x1200)], &[]),
        (&[0xDC, 0x3C, 0x07, 0x00], &[(IX, 0x1200)], &[], &[(IX, 0x1207)], &[]),
        // MULA XIX : 50000000H + 1234H x 89ABH = 4795FCBCH, XHL = 1FEH
        (&[0xDC, 0x19], &[(IX, 0x5000_0000), (DE, 0x100), (HL, 0x200)], &[(0x100, 0x34), (0x101, 0x12), (0x200, 0xAB), (0x201, 0x89)], &[(IX, 0x4795_FCBC), (HL, 0x1FE), (DE, 0x100)], &[]),
        // LDC DMAC0,WA
        (&[0xD8, 0x2E, 0x20], &[(0, 0x1234)], &[], &[(DMAC, 0x1234), (0, 0x1234)], &[]),
        // RLD A,(100H) : A = 12H, mémoire 34H, donnent 13H et 42H ; RRD : 14H et 23H
        (&[0xC1, 0x00, 0x01, 0x06], &[(0, 0x12)], &[(0x100, 0x34)], &[(0, 0x13)], &[(0x100, 0x42)]),
        (&[0xC1, 0x00, 0x01, 0x07], &[(0, 0x12)], &[(0x100, 0x34)], &[(0, 0x14)], &[(0x100, 0x23)]),
        // LDA XIX,(XIY+33H) ; LDI : (XDE+) <- (XHL+)
        (&[0xBD, 0x33, 0x34], &[(IY, 0x1000)], &[], &[(IX, 0x1033), (IY, 0x1000)], &[]),
        (&[0x83, 0x10], &[(DE, 0x55_5000), (HL, 0x33_5000), (BC, 0x700)], &[(0x33_5000, 0x77)], &[(DE, 0x55_5001), (HL, 0x33_5001), (BC, 0x6FF)], &[(0x55_5000, 0x77)]),
        // PAA XIZ : 00234567H devient 00234568H
        (&[0xEE, 0x14], &[(IZ, 0x23_4567)], &[], &[(IZ, 0x23_4568)], &[]),
        // RLC 4,HL : 1230H devient 2301H ; RRC 4,HL : 1230H devient 0123H
        (&[0xDB, 0xE8, 0x04], &[(HL, 0x1230)], &[], &[(HL, 0x2301), (CF, 1)], &[]),
        (&[0xDB, 0xE9, 0x04], &[(HL, 0x1230)], &[], &[(HL, 0x0123), (CF, 0)], &[]),
        // SRA 4,HL : 8230H devient F823H ; SRL 4,HL : 1238H devient 0123H avec C = 1
        (&[0xDB, 0xED, 0x04], &[(HL, 0x8230)], &[], &[(HL, 0xF823), (CF, 0)], &[]),
        (&[0xDB, 0xEF, 0x04], &[(HL, 0x1238)], &[], &[(HL, 0x0123), (CF, 1)], &[]),
        // SET 5,(100H) ; TSET 3,(100H) avec 00100000b : Z = 1 puis 00101000b
        (&[0xF1, 0x00, 0x01, 0xBD], &[], &[(0x100, 0x00)], &[], &[(0x100, 0x20)]),
        (&[0xF1, 0x00, 0x01, 0xAB], &[], &[(0x100, 0x20)], &[(ZF, 1)], &[(0x100, 0x28)]),
        // LINK XIZ,-8 : XSP = 300H
        (&[0xEE, 0x0C, 0xF8, 0xFF], &[(XSP, 0x300), (IZ, 0x11_2233)], &[], &[(IZ, 0x2FC), (XSP, 0x2F4)], &[(0x2FC, 0x33), (0x2FD, 0x22), (0x2FE, 0x11)]),
        (&[0xEE, 0x0D], &[(XSP, 0x2F4), (IZ, 0x2FC)], &[(0x2FC, 0x33), (0x2FD, 0x22), (0x2FE, 0x11)], &[(IZ, 0x11_2233), (XSP, 0x300)], &[]),
    ];
    let mut bus = Flat::new();
    for (op, before, mem, after, out) in cases {
        let mut st = State { pc: 0x12_0000, ..State::default() };
        for (i, &b) in op.iter().enumerate() {
            bus.set(0x12_0000 + i as u32, b);
        }
        for &(r, v) in *before {
            st.r[r] = v;
        }
        for &(a, v) in *mem {
            bus.set(a, v as u8);
        }
        Interp::step(&mut st, &mut bus, 0, &mut Fetch::default());
        for &(r, v) in *after {
            assert_eq!(st.r[r], v, "{op:02X?} registre {r}");
        }
        for &(a, v) in *out {
            assert_eq!(bus.ram[a as usize] as u32, v, "{op:02X?} en {a:X}");
        }
        bus.clear();
        n += 1;
    }
    println!("{n} exemples du manuel");
}
