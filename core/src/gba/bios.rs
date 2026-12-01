//! Repli sans le BIOS de la console : vecteurs et attentes d'interruption écrits ici, autres appels SWI
//! faits par la machine. Le pilote de son du BIOS (1Ah à 1Eh, 28h à 2Ah) n'est pas refait : les jeux
//! portent le leur.
use super::Gba;
use crate::arm::SVC;

/// Adresse de l'attente d'interruption dans le remplacement.
const WAIT: u32 = 0x140;

pub fn stub() -> Vec<u8> {
    let mut w = vec![0u32; 0x1000];
    w[..8].copy_from_slice(&[0xEAFF_FFFE, 0xEAFF_FFFE, 0xEA00_0042, 0xEAFF_FFFE, 0xEAFF_FFFE, 0xEAFF_FFFE, 0xEA00_0038, 0xEAFF_FFFE]);
    // Interruption : appelle le gestionnaire du jeu (03007FFC).
    w[0x40..0x47].copy_from_slice(&[0xE92D_500F, 0xE3A0_0301, 0xE28F_E000, 0xE510_F004, 0xE8BD_500F, 0xE25E_F004, 0xE1B0_F00E]);
    // Mot relu ensuite sur le bus du BIOS.
    w[0x47] = 0xE55E_C002;
    // IntrWait : r0 = 1 oublie les anciens drapeaux, r1 = interruptions attendues (drapeaux en 03007FF8).
    // r12 = 04000000 pendant l'attente, comme dans le BIOS : des jeux s'en servent (Bubble Bobble).
    w[0x50..0x69].copy_from_slice(&[
        0xE92D_500C, // stmfd sp!, {r2, r3, r12, lr}
        0xE14F_2000, // mrs r2, spsr
        0xE92D_0004, // stmfd sp!, {r2}
        0xE3A0_C301, // mov r12, #0x4000000
        0xE321_F01F, // msr cpsr_c, #0x1F
        0xE92D_4010, // stmfd sp!, {r4, lr}
        0xE3A0_4000, // mov r4, #0
        0xE350_0000, // cmp r0, #0
        0x0A00_0000, // beq suite
        0xE5CC_4301, // boucle : strb r4, [r12, #0x301] (arrêt)
        0xE5CC_4208, // suite : strb r4, [r12, #0x208]
        0xE15C_20B8, // ldrh r2, [r12, #-8]
        0xE012_3001, // ands r3, r2, r1
        0x1022_2003, // eorne r2, r2, r3
        0x114C_20B8, // strneh r2, [r12, #-8]
        0xE3A0_2001, // mov r2, #1
        0xE5CC_2208, // strb r2, [r12, #0x208]
        0xE353_0000, // cmp r3, #0
        0x0AFF_FFF5, // beq boucle
        0xE8BD_4010, // ldmfd sp!, {r4, lr}
        0xE321_F093, // msr cpsr_c, #0x93
        0xE8BD_0004, // ldmfd sp!, {r2}
        0xE16F_F002, // msr spsr, r2
        0xE8BD_500C, // ldmfd sp!, {r2, r3, r12, lr}
        0xE1B0_F00E, // movs pc, lr
    ]);
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn arctan(x: i32) -> (i32, i32, i32) {
    let a = -(x.wrapping_mul(x) >> 14);
    let mut b = ((0xA9 * a) >> 14) + 0x390;
    for k in [0x91C, 0xFB6, 0x16AA, 0x2081, 0x3651, 0xA2F9] {
        b = (b.wrapping_mul(a) >> 14) + k;
    }
    (x.wrapping_mul(b) >> 16, a, b)
}
fn arctan2(x: i32, y: i32) -> u32 {
    if y == 0 {
        return if x >= 0 { 0 } else { 0x8000 };
    }
    if x == 0 {
        return if y >= 0 { 0x4000 } else { 0xC000 };
    }
    let div = |a: i32, b: i32| a.wrapping_shl(14).wrapping_div(b);
    let at = |v: i32| arctan(v).0;
    let r = if y >= 0 {
        if x >= 0 && x >= y {
            at(div(y, x))
        } else if x < 0 && x.wrapping_neg() >= y {
            at(div(y, x)) + 0x8000
        } else {
            0x4000 - at(div(x, y))
        }
    } else if x <= 0 && x.wrapping_neg() > y.wrapping_neg() {
        at(div(y, x)) + 0x8000
    } else if x > 0 && x >= y.wrapping_neg() {
        at(div(y, x)) + 0x1_0000
    } else {
        0xC000 - at(div(x, y))
    };
    r as u32 & 0xFFFF
}
fn sqrt(v: u32) -> u32 {
    let mut r = (v as f64).sqrt() as u64;
    while r * r > v as u64 {
        r -= 1;
    }
    while (r + 1) * (r + 1) <= v as u64 {
        r += 1;
    }
    r as u32
}
/// Sinus du BIOS : 256 pas, 14 bits de fraction.
fn sin(a: u32) -> i32 {
    (((a & 255) as f64 * std::f64::consts::PI / 128.0).sin() * 16384.0) as i32
}

impl Gba {
    fn rd8(&mut self, a: u32) -> u32 {
        self.sys.read(a, 1)
    }
    fn rd16(&mut self, a: u32) -> u32 {
        self.sys.read(a & !1, 2)
    }
    fn rd32(&mut self, a: u32) -> u32 {
        self.sys.read(a & !3, 4)
    }
    /// Source refusée par le BIOS : dans le BIOS.
    fn bad_source(a: u32) -> bool {
        a & 0x0E00_0000 == 0
    }
    /// Octets décompressés : écrits un à un, ou par demi-mots (mémoire vidéo).
    fn put(&mut self, dst: &mut u32, v: u8, vram: bool, hold: &mut u32) {
        if !vram {
            self.sys.write(*dst, 1, v as u32);
        } else if *dst & 1 == 0 {
            *hold = v as u32;
        } else {
            self.sys.write(*dst & !1, 2, *hold | (v as u32) << 8);
        }
        *dst = dst.wrapping_add(1);
    }

    /// Appel du BIOS : `r[15]` est déjà l'adresse de retour.
    pub(super) fn swi(&mut self) {
        let pc = self.cpu.r[15];
        self.sys.at = 0x100;
        let n = if self.cpu.t != 0 {
            self.sys.read(pc.wrapping_sub(2), 2) & 0xFF
        } else {
            self.sys.read(pc.wrapping_sub(4), 4) >> 16 & 0xFF
        };
        let r: [u32; 4] = self.cpu.r[..4].try_into().unwrap();
        if self.trace {
            eprintln!("SWI {n:02X} {r:08X?} en {pc:08X}");
        }
        // Entrée et sortie du BIOS, à peu près.
        self.sys.t += 60;
        match n {
            0x00 => self.soft_reset(),
            0x01 => self.ram_reset(r[0]),
            0x02 => self.sys.halt(),
            0x03 => {
                self.sys.halt();
                self.sys.stopped = true;
            }
            0x04 | 0x05 => {
                if n == 5 {
                    self.cpu.r[0] = 1;
                    self.cpu.r[1] = 1;
                }
                self.cpu.exception(8, SVC, pc);
                self.cpu.r[15] = WAIT;
            }
            0x06 => self.div(r[0] as i32, r[1] as i32),
            0x07 => self.div(r[1] as i32, r[0] as i32),
            0x08 => self.cpu.r[0] = sqrt(r[0]),
            0x09 => {
                let (v, a, b) = arctan(r[0] as i32);
                self.cpu.r[0] = v as u32;
                self.cpu.r[1] = a as u32;
                self.cpu.r[3] = b as u32;
            }
            0x0A => {
                self.cpu.r[0] = arctan2(r[0] as i32, r[1] as i32);
                self.cpu.r[3] = 0x170;
            }
            0x0B => self.cpu_set(r[0], r[1], r[2]),
            0x0C => self.cpu_fast_set(r[0], r[1], r[2]),
            0x0D => self.cpu.r[0] = 0xBAAE_187F,
            0x0E => self.bg_affine(r[0], r[1], r[2]),
            0x0F => self.obj_affine(r[0], r[1], r[2], r[3]),
            0x10 => self.bit_unpack(r[0], r[1], r[2]),
            0x11 | 0x12 => self.lz77(r[0], r[1], n == 0x12),
            0x13 => self.huffman(r[0], r[1]),
            0x14 | 0x15 => self.run_length(r[0], r[1], n == 0x15),
            0x16 | 0x17 => self.diff8(r[0], r[1], n == 0x17),
            0x18 => self.diff16(r[0], r[1]),
            0x19 => {
                let v = self.sys.apu.bias() as u16 & 0xFC00 | if r[0] != 0 { 0x200 } else { 0 };
                self.sys.apu.set_bias(v);
            }
            0x1F => self.midi_freq(r[0], r[1], r[2]),
            0x25 => self.cpu.r[0] = 1,
            0x26 => self.soft_reset(),
            0x27 => {
                self.sys.halt();
                self.sys.stopped = r[2] & 0x80 != 0;
            }
            _ => {}
        }
        self.sys.bios_latch = 0xE3A0_2004;
        self.sys.stop = false;
    }

    fn div(&mut self, a: i32, b: i32) {
        // Division par zéro : la boucle du BIOS finit ainsi (±1, reste = numérateur).
        let (q, m) = if b == 0 { (if a < 0 { -1 } else { 1 }, a) } else { (a.wrapping_div(b), a.wrapping_rem(b)) };
        self.cpu.r[0] = q as u32;
        self.cpu.r[1] = m as u32;
        self.cpu.r[3] = q.unsigned_abs();
    }
    fn soft_reset(&mut self) {
        let flag = self.sys.read(0x0300_7FFA, 1);
        for a in (0x0300_7E00u32..0x0300_8000).step_by(4) {
            self.sys.write(a, 4, 0);
        }
        self.boot_registers();
        self.cpu.r[..13].fill(0);
        self.cpu.r[15] = if flag != 0 { 0x0200_0000 } else { 0x0800_0000 };
    }
    fn ram_reset(&mut self, flags: u32) {
        let clear = |m: &mut Self, a: u32, n: u32| {
            for i in (0..n).step_by(4) {
                m.sys.write(a + i, 4, 0);
            }
        };
        if flags & 1 != 0 {
            clear(self, 0x0200_0000, 0x4_0000);
        }
        if flags & 2 != 0 {
            clear(self, 0x0300_0000, 0x7E00);
        }
        if flags & 4 != 0 {
            clear(self, 0x0500_0000, 0x400);
        }
        if flags & 8 != 0 {
            clear(self, 0x0600_0000, 0x1_8000);
        }
        if flags & 16 != 0 {
            clear(self, 0x0700_0000, 0x400);
        }
        if flags & 32 != 0 {
            clear(self, 0x0400_0120, 0x10);
            self.sys.write(0x0400_0134, 2, 0x8000);
            self.sys.write(0x0400_0140, 2, 0);
            clear(self, 0x0400_0150, 8);
        }
        if flags & 64 != 0 {
            self.sys.write(0x0400_0084, 2, 0x80);
            for a in (0x0400_0060..0x0400_0082).step_by(2) {
                self.sys.write(a, 2, 0);
            }
            self.sys.write(0x0400_0082, 2, 0x880E);
            self.sys.write(0x0400_0088, 2, 0x200);
            for _ in 0..2 {
                self.sys.write(0x0400_0070, 2, 0x40);
                for a in (0x0400_0090..0x0400_00A0).step_by(2) {
                    self.sys.write(a, 2, 0);
                }
                self.sys.write(0x0400_0070, 2, 0);
            }
            self.sys.write(0x0400_0084, 2, 0);
        }
        if flags & 128 != 0 {
            for a in (0x0400_0004..0x0400_0060).step_by(2) {
                self.sys.write(a, 2, 0);
            }
            for a in (0x0400_00B0..0x0400_0110).step_by(2) {
                self.sys.write(a, 2, 0);
            }
            for (a, v) in [(0x0400_0020, 0x100), (0x0400_0026, 0x100), (0x0400_0030, 0x100), (0x0400_0036, 0x100)] {
                self.sys.write(a, 2, v);
            }
            self.sys.write(0x0400_0200, 2, 0);
            self.sys.write(0x0400_0202, 2, 0xFFFF);
            self.sys.write(0x0400_0204, 2, 0);
            self.sys.write(0x0400_0208, 2, 0);
        }
        self.sys.write(0x0400_0000, 2, 0x80);
        self.cpu.r[3] = 0;
    }
    fn cpu_set(&mut self, mut s: u32, mut d: u32, c: u32) {
        let n = c & 0x1F_FFFF;
        let size = if c & 1 << 26 != 0 { 4 } else { 2 };
        if Self::bad_source(s) || Self::bad_source(s.wrapping_add(n * size)) {
            return;
        }
        let fixed = c & 1 << 24 != 0;
        s &= !(size - 1);
        d &= !(size - 1);
        self.sys.t += n as u64 * 6;
        for _ in 0..n {
            let v = self.sys.read(s, size);
            self.sys.write(d, size, v);
            if !fixed {
                s = s.wrapping_add(size);
            }
            d = d.wrapping_add(size);
        }
    }
    fn cpu_fast_set(&mut self, s: u32, d: u32, c: u32) {
        let n = (c & 0x1F_FFFF).next_multiple_of(8);
        if Self::bad_source(s) || Self::bad_source(s.wrapping_add(n * 4)) {
            return;
        }
        let (mut s, mut d) = (s & !3, d & !3);
        self.sys.t += n as u64 * 3;
        for _ in 0..n {
            let v = self.sys.read(s, 4);
            self.sys.write(d, 4, v);
            if c & 1 << 24 == 0 {
                s = s.wrapping_add(4);
            }
            d = d.wrapping_add(4);
        }
    }
    fn bg_affine(&mut self, mut s: u32, mut d: u32, n: u32) {
        for _ in 0..n {
            let (cx, cy) = (self.rd32(s) as i32, self.rd32(s + 4) as i32);
            let h = |m: &mut Self, o: u32| m.rd16(s + o) as i16 as i32;
            let (x, y, sx, sy) = (h(self, 8), h(self, 10), h(self, 12), h(self, 14));
            let a = self.rd16(s + 16) >> 8;
            let (sn, cs) = (sin(a), sin(a + 64));
            let (pa, pb, pc, pd) = (sx * cs >> 14, -(sx * sn >> 14), sy * sn >> 14, sy * cs >> 14);
            for (i, v) in [pa, pb, pc, pd].into_iter().enumerate() {
                self.sys.write(d + 2 * i as u32, 2, v as u32 & 0xFFFF);
            }
            let ox = cx.wrapping_sub(pa.wrapping_mul(x)).wrapping_sub(pb.wrapping_mul(y));
            let oy = cy.wrapping_sub(pc.wrapping_mul(x)).wrapping_sub(pd.wrapping_mul(y));
            self.sys.write(d + 8, 4, ox as u32);
            self.sys.write(d + 12, 4, oy as u32);
            s += 20;
            d += 16;
        }
    }
    fn obj_affine(&mut self, mut s: u32, mut d: u32, n: u32, step: u32) {
        for _ in 0..n {
            let sx = self.rd16(s) as i16 as i32;
            let sy = self.rd16(s + 2) as i16 as i32;
            let a = self.rd16(s + 4) >> 8;
            let (sn, cs) = (sin(a), sin(a + 64));
            for v in [sx * cs >> 14, -(sx * sn >> 14), sy * sn >> 14, sy * cs >> 14] {
                self.sys.write(d, 2, v as u32 & 0xFFFF);
                d = d.wrapping_add(step);
            }
            s += 8;
        }
    }
    fn bit_unpack(&mut self, mut s: u32, mut d: u32, info: u32) {
        let len = self.rd16(info);
        let (sw, dw) = (self.rd8(info + 2), self.rd8(info + 3));
        let off = self.rd32(info + 4);
        if Self::bad_source(s) || ![1, 2, 4, 8].contains(&sw) || ![1, 2, 4, 8, 16, 32].contains(&dw) {
            return;
        }
        let (mut out, mut n) = (0u32, 0);
        for _ in 0..len {
            let b = self.rd8(s);
            s += 1;
            for k in (0..8).step_by(sw as usize) {
                let mut v = b >> k & ((1 << sw) - 1);
                if v != 0 || off >> 31 != 0 {
                    v = v.wrapping_add(off & 0x7FFF_FFFF);
                }
                out |= v << n;
                n += dw;
                if n >= 32 {
                    self.sys.write(d, 4, out);
                    d += 4;
                    out = 0;
                    n = 0;
                }
            }
        }
    }
    fn lz77(&mut self, mut s: u32, mut d: u32, vram: bool) {
        let head = self.rd32(s);
        if Self::bad_source(s) || Self::bad_source(s.wrapping_add(head >> 8 & 0x1F_FFFF)) {
            return;
        }
        s += 4;
        let mut left = head >> 8;
        self.sys.t += left as u64 * 8;
        let mut hold = 0;
        while left > 0 {
            let f = self.rd8(s);
            s += 1;
            for k in (0..8).rev() {
                if f >> k & 1 == 0 {
                    let v = self.rd8(s) as u8;
                    s += 1;
                    self.put(&mut d, v, vram, &mut hold);
                    left -= 1;
                } else {
                    let c = self.rd8(s) << 8 | self.rd8(s + 1);
                    s += 2;
                    let back = (c & 0xFFF) + 1;
                    for _ in 0..(c >> 12) + 3 {
                        let from = d.wrapping_sub(back);
                        // Octet encore en attente du demi-mot : pas encore en mémoire.
                        let v = self.rd8(from) as u8;
                        self.put(&mut d, v, vram, &mut hold);
                        left = left.saturating_sub(1);
                    }
                }
                if left == 0 {
                    break;
                }
            }
        }
    }
    fn huffman(&mut self, s: u32, mut d: u32) {
        let head = self.rd32(s);
        if Self::bad_source(s) {
            return;
        }
        let bits = head & 15;
        if bits == 0 || bits > 8 {
            return;
        }
        let mut left = (head >> 8) as i64;
        self.sys.t += left as u64 * 12;
        let tree = s + 5;
        let size = self.rd8(s + 4) * 2 + 1;
        let mut p = s + 4 + size + 1;
        let (mut node, mut out, mut n) = (tree, 0u32, 0);
        while left > 0 {
            let w = self.rd32(p);
            p += 4;
            for k in (0..32).rev() {
                let v = self.rd8(node);
                let next = (node & !1) + (v & 0x3F) * 2 + 2;
                let right = w >> k & 1;
                let leaf = v & if right != 0 { 0x40 } else { 0x80 } != 0;
                node = next + right;
                if !leaf {
                    continue;
                }
                let v = self.rd8(node) & ((1 << bits) - 1);
                node = tree;
                out |= v << n;
                n += bits;
                if n >= 32 {
                    self.sys.write(d, 4, out);
                    d += 4;
                    out = 0;
                    n = 0;
                    left -= 4;
                    if left <= 0 {
                        break;
                    }
                }
            }
        }
    }
    fn run_length(&mut self, mut s: u32, mut d: u32, vram: bool) {
        let head = self.rd32(s);
        if Self::bad_source(s) || Self::bad_source(s.wrapping_add(head >> 8 & 0x1F_FFFF)) {
            return;
        }
        s += 4;
        let mut left = head >> 8;
        self.sys.t += left as u64 * 6;
        let mut hold = 0;
        while left > 0 {
            let f = self.rd8(s);
            s += 1;
            let (n, rep) = if f & 0x80 != 0 { ((f & 0x7F) + 3, true) } else { ((f & 0x7F) + 1, false) };
            for _ in 0..n {
                let v = self.rd8(s) as u8;
                if !rep {
                    s += 1;
                }
                self.put(&mut d, v, vram, &mut hold);
            }
            if rep {
                s += 1;
            }
            left = left.saturating_sub(n);
        }
    }
    fn diff8(&mut self, mut s: u32, mut d: u32, vram: bool) {
        let n = self.rd32(s) >> 8;
        if Self::bad_source(s) {
            return;
        }
        s += 4;
        let mut v = 0u8;
        let mut hold = 0;
        for _ in 0..n {
            v = v.wrapping_add(self.rd8(s) as u8);
            s += 1;
            self.put(&mut d, v, vram, &mut hold);
        }
    }
    fn diff16(&mut self, mut s: u32, mut d: u32) {
        let n = self.rd32(s) >> 8;
        if Self::bad_source(s) {
            return;
        }
        s += 4;
        let mut v = 0u32;
        for _ in (0..n).step_by(2) {
            v = v + self.rd16(s) & 0xFFFF;
            s += 2;
            self.sys.write(d, 2, v);
            d += 2;
        }
    }
    fn midi_freq(&mut self, wave: u32, key: u32, fine: u32) {
        const F: [u32; 12] = [
            2147483648, 2275179671, 2410468894, 2553802834, 2705659852, 2866546760, 3037000500, 3217589947, 3408917802, 3611622603, 3826380858, 4053909305,
        ];
        let (key, fine) = if key > 178 { (178, 255 << 24) } else { (key, fine << 24) };
        let f = |k: u32| F[(k % 12) as usize] >> (14 - k / 12);
        let hi = |a: u32, b: u32| (a as u64 * b as u64 >> 32) as u32;
        let (a, b) = (f(key), f(key + 1));
        let freq = self.rd32(wave + 4);
        self.cpu.r[0] = hi(freq, a.wrapping_add(hi(b.wrapping_sub(a), fine)));
    }
}
