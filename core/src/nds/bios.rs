//! Repli sans les BIOS de la console : vecteurs écrits ici (interruptions) et appels SWI faits par la
//! machine. Les décompressions « par rappels » (12h, 13h, 15h) appellent des fonctions du jeu : seules leurs
//! formes ordinaires sont faites.
use super::spi::crc16;
use super::Nds;

/// Vecteurs : boucles, et gestionnaire d'interruption (appelle celui du jeu, en DTCM + 3FFCh ou 3FFFFFCh).
pub fn stub(cpu: usize) -> Vec<u8> {
    let irq9: [u32; 9] = [
        0xE92D500F, // stmfd sp!, {r0-r3, r12, lr}
        0xEE190F11, // mrc p15, 0, r0, c9, c1, 0
        0xE1A00620, // mov r0, r0, lsr #12
        0xE1A00600, // mov r0, r0, lsl #12
        0xE2800901, // add r0, r0, #0x4000
        0xE28FE000, // add lr, pc, #0
        0xE510F004, // ldr pc, [r0, #-4]
        0xE8BD500F, // ldmfd sp!, {r0-r3, r12, lr}
        0xE25EF004, // subs pc, lr, #4
    ];
    let irq7: [u32; 6] = [
        0xE92D500F,
        0xE3A00301, // mov r0, #0x4000000
        0xE28FE000,
        0xE510F004,
        0xE8BD500F,
        0xE25EF004,
    ];
    let mut w = vec![0xEAFF_FFFEu32; if cpu == 0 { 0x400 } else { 0x1000 }];
    // Vecteur d'interruption (18h) : saut vers 100h.
    w[6] = 0xEA00_0038;
    // Instruction non définie : retour.
    w[1] = 0xE1B0_F00E;
    if cpu == 0 {
        w[0x40..0x49].copy_from_slice(&irq9);
    } else {
        w[0x40..0x46].copy_from_slice(&irq7);
    }
    w.into_iter().flat_map(u32::to_le_bytes).collect()
}

impl Nds {
    fn rd(&mut self, c: usize, a: u32, size: u32) -> u32 {
        self.sys.read(c, a & !(size - 1), size)
    }
    fn wr(&mut self, c: usize, a: u32, size: u32, v: u32) {
        self.sys.write(c, a & !(size - 1), size, v)
    }
    /// SWI : numéro lu dans l'instruction qui précède PC.
    pub(super) fn hle_swi(&mut self, c: usize) {
        let pc = self.cpu[c].r[15];
        let thumb = self.cpu[c].t != 0;
        let n = if thumb { self.rd(c, pc - 2, 2) & 0xFF } else { self.rd(c, pc - 4, 4) >> 16 & 0xFF };
        let r = self.cpu[c].r;
        match (n, c) {
            (0x00, _) => {
                // Redémarrage logiciel.
                let base = if c == 0 { (self.sys.mem.dtcm_base.wrapping_add(0x3E00), 0x027F_FE24) } else { (0x0380_FE00, 0x027F_FE34) };
                for k in 0..128 {
                    self.wr(c, base.0.wrapping_add(k * 4), 4, 0);
                }
                let entry = self.rd(c, base.1, 4);
                let a = &mut self.cpu[c];
                for x in a.r[..13].iter_mut() {
                    *x = 0;
                }
                a.r[13] = base.0.wrapping_add(0x100);
                a.r[14] = entry;
                a.r[15] = entry & !3;
                a.t = 0;
            }
            (0x03, _) => self.time[c] += r[0].wrapping_mul(4).min(0x10_0000) as u64,
            (0x04 | 0x05, _) => {
                let (discard, mask) = if n == 5 { (1, 1) } else { (r[0], r[1]) };
                let at = if c == 0 { self.sys.mem.dtcm_base.wrapping_add(0x3FF8) } else { 0x0380_FFF8 };
                let first = discard != 0 && self.waiting[c] != pc;
                let flags = self.rd(c, at, 4);
                if first {
                    self.wr(c, at, 4, flags & !mask);
                }
                self.sys.ime[c] = true;
                if !first && flags & mask != 0 || (discard == 0 && flags & mask != 0) {
                    self.wr(c, at, 4, flags & !mask);
                    self.waiting[c] = 0;
                } else {
                    // Rejoué après l'interruption.
                    self.waiting[c] = pc;
                    self.cpu[c].r[15] = pc - if thumb { 2 } else { 4 };
                    if !self.sys.irq_pending(c) {
                        self.sys.halted[c] = true;
                    }
                }
            }
            (0x06, _) => {
                if !self.sys.irq_pending(c) {
                    self.sys.halted[c] = true;
                }
            }
            (0x07, 1) => self.sys.halted[1] = !self.sys.irq_pending(1),
            (0x08, 1) => {}
            (0x09, _) => {
                let (a, b) = (r[0] as i32, r[1] as i32);
                let (q, m) = if b == 0 { (if a < 0 { -1 } else { 1 }, a) } else { (a.wrapping_div(b), a.wrapping_rem(b)) };
                let x = &mut self.cpu[c].r;
                x[0] = q as u32;
                x[1] = m as u32;
                x[3] = q.unsigned_abs();
            }
            (0x0B, _) => {
                let size = if r[2] & 1 << 26 != 0 { 4 } else { 2 };
                let (mut s, mut d) = (r[0], r[1]);
                let fixed = r[2] & 1 << 24 != 0;
                for _ in 0..r[2] & 0x1F_FFFF {
                    let v = self.rd(c, s, size);
                    self.wr(c, d, size, v);
                    d = d.wrapping_add(size);
                    if !fixed {
                        s = s.wrapping_add(size);
                    }
                }
            }
            (0x0C, _) => {
                let (mut s, mut d) = (r[0], r[1]);
                let fixed = r[2] & 1 << 24 != 0;
                let n = (r[2] & 0x1F_FFFF).div_ceil(8) * 8;
                for _ in 0..n {
                    let v = self.rd(c, s, 4);
                    self.wr(c, d, 4, v);
                    d = d.wrapping_add(4);
                    if !fixed {
                        s = s.wrapping_add(4);
                    }
                }
            }
            (0x0D, _) => {
                let v = r[0] as f64;
                self.cpu[c].r[0] = v.sqrt() as u32;
            }
            (0x0E, _) => {
                let mut crc = r[0] as u16;
                for k in 0..r[2] {
                    let b = self.rd(c, r[1].wrapping_add(k), 1) as u8;
                    crc = crc16(&[b], crc);
                }
                self.cpu[c].r[0] = crc as u32;
            }
            (0x0F, _) => self.cpu[c].r[0] = 0,
            (0x10, _) => self.bit_unpack(c, r[0], r[1], r[2]),
            (0x11, _) => self.lz77(c, r[0], r[1], false),
            (0x12, _) => self.lz77(c, r[0], r[1], true),
            (0x13, _) => self.huffman(c, r[0], r[1]),
            (0x14, _) => self.run_length(c, r[0], r[1], false),
            (0x15, _) => self.run_length(c, r[0], r[1], true),
            (0x16, 0) => self.unfilter(c, r[0], r[1], 1, 1),
            (0x18, 0) => self.unfilter(c, r[0], r[1], 2, 2),
            (0x1A, 1) => {
                // Sinus : un quart de période en 64 pas.
                let v = ((r[0] & 0x3F) as f64 / 64.0 * std::f64::consts::FRAC_PI_2).sin() * 32768.0;
                self.cpu[c].r[0] = v.round().min(32767.0) as u32;
            }
            (0x1B, 1) => {
                let v = (2f64.powf((r[0] % 768) as f64 / 768.0) - 1.0) * 65536.0;
                self.cpu[c].r[0] = v.round().min(65535.0) as u32;
            }
            (0x1C, 1) => {
                // Volume : -72,3 dB à 0 dB en 724 pas, sur quatre plages de décalage.
                let i = (r[0] % 724) as f64;
                let lin = 128.0 * 10f64.powf((i - 723.0) / 200.0);
                let shift = if i >= 723.0 - 120.0 { 1.0 } else if i >= 723.0 - 240.0 { 4.0 } else { 16.0 };
                let shift = if shift == 1.0 { 1.0 } else { shift };
                self.cpu[c].r[0] = (lin * shift).round().clamp(0.0, 127.0) as u32;
            }
            (0x1F, 1) => {
                if r[2] & 0xC0 == 0x80 && !self.sys.irq_pending(1) {
                    self.sys.halted[1] = true;
                }
            }
            _ => {
                if self.report.len() < 20 {
                    self.report.push(format!("SWI {n:02X}h de l'ARM{} non fait (BIOS remplacé)", [9, 7][c]));
                }
            }
        }
    }

    /// Octets de sortie rangés par mots de 16 bits si la mémoire ne prend pas les octets.
    fn emit(&mut self, c: usize, d: u32, data: &[u8], half: bool) {
        if half {
            for (i, p) in data.chunks(2).enumerate() {
                let v = p[0] as u32 | (*p.get(1).unwrap_or(&0) as u32) << 8;
                self.wr(c, d.wrapping_add(i as u32 * 2), 2, v);
            }
        } else {
            for (i, &b) in data.iter().enumerate() {
                self.wr(c, d.wrapping_add(i as u32), 1, b as u32);
            }
        }
    }
    fn bit_unpack(&mut self, c: usize, s: u32, d: u32, info: u32) {
        let len = self.rd(c, info, 2);
        let (sw, dw) = (self.rd(c, info + 2, 1), self.rd(c, info + 3, 1));
        let base = self.rd(c, info + 4, 4);
        let (off, zero) = (base & 0x7FFF_FFFF, base >> 31 != 0);
        let (mut acc, mut bits, mut at) = (0u32, 0, d);
        for k in 0..len {
            let b = self.rd(c, s.wrapping_add(k), 1);
            let mut i = 0;
            while i < 8 && sw != 0 {
                let v = b >> i & ((1 << sw) - 1);
                let v = if v != 0 || zero { v + off } else { 0 };
                acc |= v << bits;
                bits += dw;
                if bits >= 32 {
                    self.wr(c, at, 4, acc);
                    at = at.wrapping_add(4);
                    acc = 0;
                    bits = 0;
                }
                i += sw;
            }
        }
    }
    fn lz77(&mut self, c: usize, s: u32, d: u32, half: bool) {
        let len = (self.rd(c, s, 4) >> 8) as usize;
        let mut out: Vec<u8> = Vec::with_capacity(len);
        let mut p = s.wrapping_add(4);
        let mut byte = |m: &mut Nds| {
            let v = m.rd(c, p, 1);
            p = p.wrapping_add(1);
            v
        };
        while out.len() < len {
            let f = byte(self);
            for k in (0..8).rev() {
                if out.len() >= len {
                    break;
                }
                if f >> k & 1 == 0 {
                    let v = byte(self);
                    out.push(v as u8);
                } else {
                    let (a, b) = (byte(self), byte(self));
                    let (n, back) = ((a >> 4) + 3, ((a & 15) << 8 | b) as usize + 1);
                    for _ in 0..n {
                        if out.len() >= len {
                            break;
                        }
                        let v = out.len().checked_sub(back).map_or(0, |i| out[i]);
                        out.push(v);
                    }
                }
            }
        }
        self.emit(c, d, &out, half);
    }
    fn run_length(&mut self, c: usize, s: u32, d: u32, half: bool) {
        let len = (self.rd(c, s, 4) >> 8) as usize;
        let mut out: Vec<u8> = Vec::with_capacity(len);
        let mut p = s.wrapping_add(4);
        while out.len() < len {
            let f = self.rd(c, p, 1);
            p = p.wrapping_add(1);
            if f & 0x80 != 0 {
                let v = self.rd(c, p, 1) as u8;
                p = p.wrapping_add(1);
                out.extend(std::iter::repeat_n(v, (f & 0x7F) as usize + 3));
            } else {
                for _ in 0..(f & 0x7F) + 1 {
                    let v = self.rd(c, p, 1) as u8;
                    p = p.wrapping_add(1);
                    out.push(v);
                }
            }
        }
        out.truncate(len);
        self.emit(c, d, &out, half);
    }
    fn huffman(&mut self, c: usize, s: u32, d: u32) {
        let head = self.rd(c, s, 4);
        let (bits, len) = (head & 15, head >> 8);
        let tree = s.wrapping_add(4);
        let size = (self.rd(c, tree, 1) + 1) * 2;
        let mut p = tree.wrapping_add(size);
        let (mut acc, mut n, mut done, mut at) = (0u32, 0, 0, d);
        let root = tree.wrapping_add(1);
        let mut node = root;
        while done < len && bits != 0 {
            let w = self.rd(c, p, 4);
            p = p.wrapping_add(4);
            for k in (0..32).rev() {
                let v = self.rd(c, node, 1);
                let bit = w >> k & 1;
                let leaf = v & if bit != 0 { 0x40 } else { 0x80 } != 0;
                node = (node & !1).wrapping_add((v & 0x3F) * 2 + 2 + bit);
                if leaf {
                    acc |= self.rd(c, node, 1) << n;
                    n += bits;
                    node = root;
                    if n >= 32 {
                        self.wr(c, at, 4, acc);
                        at = at.wrapping_add(4);
                        done += 4;
                        acc = 0;
                        n = 0;
                        if done >= len {
                            break;
                        }
                    }
                }
            }
        }
    }
    fn unfilter(&mut self, c: usize, s: u32, d: u32, unit: u32, out: u32) {
        let len = self.rd(c, s, 4) >> 8;
        let mut v = 0u32;
        for k in 0..len / unit {
            v = v.wrapping_add(self.rd(c, s.wrapping_add(4 + k * unit), unit));
            self.wr(c, d.wrapping_add(k * unit), out, v);
        }
    }
}
