//! Interpréteur de référence : il n'exécute les jeux que pour la vérification. `exec` sert aussi de routine
//! partagée pour les instructions rares du code traduit (BCD, transferts lointains, chaînes répétées…).
//!
//! Drapeaux laissés indéfinis par Intel, choix tenus par l'interpréteur et le traducteur : AF = 0 après les
//! décalages, rotations exclues (inchangé) ; OF d'un décalage de plusieurs bits = formule du décalage d'un
//! bit ; MUL/IMUL : ZF, SF, PF selon la moitié basse, AF = 0 ; BSF/BSR : SF, PF selon la source, CF = OF =
//! AF = 0 ; BT* : CF seul change ; DIV : rien ne change.
use super::decode::{decode, Insn, OP_UD, SEG_NONE};
use super::*;

#[inline]
fn mask(size: u32) -> u32 {
    if size == 4 {
        !0
    } else {
        (1 << (8 * size)) - 1
    }
}
#[inline]
fn msb(v: u32, size: u32) -> u32 {
    v >> (8 * size - 1) & 1
}
pub fn sext(v: u32, size: u32) -> u32 {
    match size {
        1 => v as u8 as i8 as i32 as u32,
        2 => v as u16 as i16 as i32 as u32,
        _ => v,
    }
}

/// ZF, SF, PF d'un résultat.
pub fn szp(r: u32, size: u32) -> u32 {
    let r = r & mask(size);
    (if r == 0 { ZF } else { 0 }) | msb(r, size) << 7 | (((r as u8).count_ones() & 1 ^ 1) << 2)
}

/// Opération arithmétique ou logique `k` (ADD OR ADC SBB AND SUB XOR CMP) : (résultat, six drapeaux).
pub fn alu(k: u32, a: u32, b: u32, cf: u32, size: u32) -> (u32, u32) {
    let m = mask(size);
    let (a, b) = (a & m, b & m);
    match k {
        0 | 2 => {
            let cin = if k == 2 { cf } else { 0 };
            let w = a as u64 + b as u64 + cin as u64;
            let r = w as u32 & m;
            let of = msb(!(a ^ b) & (a ^ r), size);
            (r, szp(r, size) | (w >> (8 * size)) as u32 & 1 | (a ^ b ^ r) & AF | of << 11)
        }
        3 | 5 | 7 => {
            let cin = if k == 3 { cf } else { 0 };
            let r = a.wrapping_sub(b).wrapping_sub(cin) & m;
            let c = ((a as u64) < b as u64 + cin as u64) as u32;
            let of = msb((a ^ b) & (a ^ r), size);
            (r, szp(r, size) | c | (a ^ b ^ r) & AF | of << 11)
        }
        _ => {
            let r = match k {
                1 => a | b,
                4 => a & b,
                _ => a ^ b,
            };
            (r, szp(r, size))
        }
    }
}

/// Décalage ou rotation `k` (ROL ROR RCL RCR SHL SHR SHL SAR) : (résultat, drapeaux).
pub fn shift(k: u32, a: u32, count: u32, size: u32, f: u32) -> (u32, u32) {
    let n = count & 31;
    if n == 0 {
        return (a, f);
    }
    let bits = 8 * size;
    let m = mask(size);
    let a = a & m;
    let of_l = |r: u32, cf: u32| (msb(r, size) ^ cf) << 11;
    let of_r = |r: u32| (msb(r, size) ^ (r >> (bits - 2) & 1)) << 11;
    match k {
        0 | 1 => {
            let s = n % bits;
            let s = if k == 0 { s } else { (bits - s) % bits };
            let r = if s == 0 { a } else { (a << s | a >> (bits - s)) & m };
            let (cf, of) = if k == 0 { (r & 1, of_l(r, r & 1)) } else { (msb(r, size), of_r(r)) };
            (r, f & !(CF | OF) | cf | of)
        }
        2 | 3 => {
            let w = bits + 1;
            let s = n % w;
            if s == 0 {
                // Tour complet : valeur et CF inchangés ; OF selon la formule.
                let cf = f & CF;
                return (a, f & !OF | if k == 2 { of_l(a, cf) } else { of_r(a) });
            }
            let v = a as u64 | ((f & CF) as u64) << bits;
            let s = if k == 2 { s } else { w - s };
            let t = v << s | v >> (w - s);
            let r = t as u32 & m;
            let cf = (t >> bits) as u32 & 1;
            (r, f & !(CF | OF) | cf | if k == 2 { of_l(r, cf) } else { of_r(r) })
        }
        4 | 6 => {
            let t = (a as u64) << n;
            let r = t as u32 & m;
            let cf = (t >> bits) as u32 & 1;
            (r, szp(r, size) | cf | of_l(r, cf))
        }
        5 => {
            let r = a >> n;
            let cf = a >> (n - 1) & 1;
            (r, szp(r, size) | cf | of_r(r))
        }
        _ => {
            let s = sext(a, size) as i32;
            let r = (s >> n) as u32 & m;
            let cf = (s >> (n - 1)) as u32 & 1;
            (r, szp(r, size) | cf)
        }
    }
}

/// SHLD / SHRD.
pub fn shift_double(left: bool, a: u32, b: u32, count: u32, size: u32, f: u32) -> (u32, u32) {
    let n = count & 31;
    if n == 0 {
        return (a, f);
    }
    let bits = 8 * size;
    let m = mask(size);
    let (a, b) = (a & m, b & m);
    let (r, cf);
    if size == 4 {
        let t = if left { ((a as u64) << 32 | b as u64) << n } else { ((b as u64) << 32 | a as u64) >> n };
        r = if left { (t >> 32) as u32 } else { t as u32 };
        cf = if left { a >> (32 - n) } else { a >> (n - 1) } & 1;
    } else {
        // 16 bits : l'opérande source se répète au-delà de 16 (indéfini chez Intel).
        let t = if left { (a as u64) << 32 | (b as u64) << 16 | a as u64 } else { (a as u64) << 32 | (b as u64) << 16 | a as u64 };
        if left {
            r = ((t << n) >> 32) as u32 & m;
            cf = ((t << n) >> 48) as u32 & 1;
        } else {
            r = (t >> n) as u32 & m;
            cf = (t >> (n - 1)) as u32 & 1;
        }
    }
    let of = (msb(r, size) ^ msb(a, size)) << 11;
    let _ = bits;
    (r, szp(r, size) | cf | of)
}

pub fn cond(f: u32, cc: u32) -> bool {
    let sf_of = (f >> 7 ^ f >> 11) & 1 != 0;
    let r = match cc >> 1 {
        0 => f & OF != 0,
        1 => f & CF != 0,
        2 => f & ZF != 0,
        3 => f & (CF | ZF) != 0,
        4 => f & SF != 0,
        5 => f & PF != 0,
        6 => sf_of,
        _ => sf_of || f & ZF != 0,
    };
    r != (cc & 1 != 0)
}

impl Cpu {
    pub fn reg(&self, r: usize, size: u32) -> u32 {
        match size {
            1 => {
                if r < 4 {
                    self.r[r] & 0xFF
                } else {
                    self.r[r - 4] >> 8 & 0xFF
                }
            }
            2 => self.r[r] & 0xFFFF,
            _ => self.r[r],
        }
    }
    pub fn set_reg(&mut self, r: usize, size: u32, v: u32) {
        match size {
            1 => {
                if r < 4 {
                    self.r[r] = self.r[r] & !0xFF | v & 0xFF
                } else {
                    self.r[r - 4] = self.r[r - 4] & !0xFF00 | (v & 0xFF) << 8
                }
            }
            2 => self.r[r] = self.r[r] & 0xFFFF_0000 | v & 0xFFFF,
            _ => self.r[r] = v,
        }
    }
    /// Base du segment d'un accès : FS et GS seuls ont une base non nulle.
    pub fn base_of(&self, seg: u8) -> u32 {
        if seg == SEG_NONE {
            0
        } else {
            self.seg_base[seg as usize]
        }
    }
    /// Adresse effective (sans segment).
    pub fn lea(&self, i: &Insn) -> u32 {
        let mut a = i.disp;
        if i.base < 8 {
            a = a.wrapping_add(self.r[i.base as usize]);
        }
        if i.index < 8 {
            a = a.wrapping_add(self.r[i.index as usize] << i.scale);
        }
        if i.a16 {
            a &= 0xFFFF;
        }
        a
    }
    pub fn ea(&self, i: &Insn) -> u32 {
        if matches!(i.op, 0xA0..=0xA3) {
            return i.disp.wrapping_add(self.base_of(i.seg));
        }
        if i.op == 0x1F7 {
            // MASKMOVQ : DS:EDI.
            let a = if i.a16 { self.r[EDI] & 0xFFFF } else { self.r[EDI] };
            return a.wrapping_add(self.base_of(i.seg));
        }
        if !i.has_modrm || !i.is_mem() {
            return 0;
        }
        self.lea(i).wrapping_add(self.base_of(i.seg))
    }
    fn rm(&mut self, i: &Insn, ea: u32, size: u32) -> R<u32> {
        if i.is_mem() {
            self.rd_n(ea, size)
        } else {
            Ok(self.reg(i.rm(), size))
        }
    }
    fn set_rm(&mut self, i: &Insn, ea: u32, size: u32, v: u32) -> R<()> {
        if i.is_mem() {
            self.wr_n(ea, size, v)
        } else {
            self.set_reg(i.rm(), size, v);
            Ok(())
        }
    }
    pub fn push(&mut self, size: u32, v: u32) -> R<()> {
        let sp = self.r[ESP].wrapping_sub(size);
        self.wr_n(sp, size, v)?;
        self.r[ESP] = sp;
        Ok(())
    }
    pub fn pop_n(&mut self, size: u32) -> R<u32> {
        let v = self.rd_n(self.r[ESP], size)?;
        self.r[ESP] = self.r[ESP].wrapping_add(size);
        Ok(v)
    }

    /// Décode l'instruction à `pc`.
    pub fn fetch(&mut self, pc: u32) -> R<Insn> {
        let mem = &mut self.mem;
        let r = decode(pc, &mut |a| match mem.phys(a) {
            Some(p) => Ok(mem.ram[p as usize]),
            None => Err(a),
        });
        r.map_err(|a| {
            self.fault_addr = a;
            self.fault_err = 0x10;
            Stop::Fault(EXC_PF)
        })
    }

    /// Exécute une instruction. Une faute laisse `eip` sur elle et l'état d'avant (REP : itérations faites).
    pub fn step(&mut self) -> R<()> {
        let i = self.fetch(self.eip)?;
        let ea = if i.op == 0x8F && i.base == ESP as u8 && i.is_mem() {
            // POP mémoire : ESP déjà augmenté dans l'adresse.
            self.ea(&i).wrapping_add(i.vsize())
        } else {
            self.ea(&i)
        };
        self.eip = exec(self, &i, ea)?;
        self.budget = self.budget.wrapping_sub(1);
        Ok(())
    }
}

fn iter_regs(c: &Cpu, a16: bool) -> (u32, u32, u32) {
    if a16 {
        (c.r[ECX] & 0xFFFF, c.r[ESI] & 0xFFFF, c.r[EDI] & 0xFFFF)
    } else {
        (c.r[ECX], c.r[ESI], c.r[EDI])
    }
}
fn set16(r: &mut u32, v: u32, a16: bool) {
    *r = if a16 { *r & 0xFFFF_0000 | v & 0xFFFF } else { v };
}

/// Instructions de chaîne, répétées ou non.
fn string(c: &mut Cpu, i: &Insn) -> R<()> {
    let size = if i.op & 1 == 0 { 1 } else { i.vsize() };
    let step = if c.eflags & DF != 0 { size.wrapping_neg() } else { size };
    let src_base = c.base_of(i.seg);
    let es = c.seg_base[ES];
    loop {
        let (cx, si, di) = iter_regs(c, i.a16);
        if i.rep != 0 && cx == 0 {
            return Ok(());
        }
        let (s, d) = (si.wrapping_add(src_base), di.wrapping_add(es));
        let mut fl = None;
        let (mut adv_s, mut adv_d) = (false, false);
        match i.op {
            0x6C | 0x6D => {
                let v = c.mem.port_in(c.r[EDX] as u16, size);
                c.wr_n(d, size, v)?;
                adv_d = true;
            }
            0x6E | 0x6F => {
                let v = c.rd_n(s, size)?;
                c.mem.port_out(c.r[EDX] as u16, size, v);
                adv_s = true;
            }
            0xA4 | 0xA5 => {
                let v = c.rd_n(s, size)?;
                c.wr_n(d, size, v)?;
                adv_s = true;
                adv_d = true;
                // Copie par blocs : même résultat qu'élément par élément.
                if i.rep != 0 && !i.a16 && step == size && cx > 8 {
                    let n = bulk_copy(c, s.wrapping_add(size), d.wrapping_add(size), size, cx - 1);
                    c.r[ESI] = c.r[ESI].wrapping_add(n * size);
                    c.r[EDI] = c.r[EDI].wrapping_add(n * size);
                    c.r[ECX] = c.r[ECX].wrapping_sub(n);
                }
            }
            0xA6 | 0xA7 => {
                let a = c.rd_n(s, size)?;
                let b = c.rd_n(d, size)?;
                fl = Some(alu(7, a, b, 0, size).1);
                adv_s = true;
                adv_d = true;
            }
            0xAA | 0xAB => {
                c.wr_n(d, size, c.reg(EAX, size))?;
                adv_d = true;
                if i.rep != 0 && !i.a16 && step == size && cx > 8 {
                    let v = c.reg(EAX, size);
                    let n = bulk_fill(c, d.wrapping_add(size), size, v, cx - 1);
                    c.r[EDI] = c.r[EDI].wrapping_add(n * size);
                    c.r[ECX] = c.r[ECX].wrapping_sub(n);
                }
            }
            0xAC | 0xAD => {
                let v = c.rd_n(s, size)?;
                c.set_reg(EAX, size, v);
                adv_s = true;
            }
            _ => {
                let b = c.rd_n(d, size)?;
                fl = Some(alu(7, c.reg(EAX, size), b, 0, size).1);
                adv_d = true;
            }
        }
        let (cx, si, di) = iter_regs(c, i.a16);
        if adv_s {
            set16(&mut c.r[ESI], si.wrapping_add(step), i.a16);
        }
        if adv_d {
            set16(&mut c.r[EDI], di.wrapping_add(step), i.a16);
        }
        if let Some(f) = fl {
            c.set_arith(f);
        }
        if i.rep == 0 {
            return Ok(());
        }
        set16(&mut c.r[ECX], cx.wrapping_sub(1), i.a16);
        if let Some(f) = fl {
            if (f & ZF != 0) != (i.rep == 0xF3) {
                return Ok(());
            }
        }
    }
}

/// Éléments copiés d'un coup (mémoire vive en accès direct, dans une page de chaque côté, sans recouvrement
/// qui changerait le résultat).
fn bulk_copy(c: &mut Cpu, s: u32, d: u32, size: u32, max: u32) -> u32 {
    let n = (max as u64 * size as u64).min(0x1000 - (s & 0xFFF) as u64).min(0x1000 - (d & 0xFFF) as u64) as u32 / size;
    let (r, w) = (c.mem.rd[(s >> 12) as usize], c.mem.wr[(d >> 12) as usize]);
    if n == 0 || r == 0 || w == 0 {
        return 0;
    }
    let (sp, dp) = (r.wrapping_add(s as usize), w.wrapping_add(d as usize));
    let len = (n * size) as usize;
    if dp > sp && dp < sp + len {
        return 0;
    }
    // SAFETY : les deux plages sont dans une page de mémoire vive en accès direct.
    unsafe { std::ptr::copy(sp as *const u8, dp as *mut u8, len) };
    n
}
fn bulk_fill(c: &mut Cpu, d: u32, size: u32, v: u32, max: u32) -> u32 {
    let n = (max as u64 * size as u64).min(0x1000 - (d & 0xFFF) as u64) as u32 / size;
    let w = c.mem.wr[(d >> 12) as usize];
    if n == 0 || w == 0 {
        return 0;
    }
    let p = w.wrapping_add(d as usize);
    let b = v.to_le_bytes();
    // SAFETY : plage d'une page de mémoire vive en accès direct.
    let out = unsafe { std::slice::from_raw_parts_mut(p as *mut u8, (n * size) as usize) };
    if size == 1 || (b[0] == b[1] && (size == 2 || (b[0] == b[2] && b[0] == b[3]))) {
        out.fill(b[0]);
    } else {
        for ch in out.chunks_exact_mut(size as usize) {
            ch.copy_from_slice(&b[..size as usize]);
        }
    }
    n
}

/// Exécute `i` (opérande mémoire à `ea`) ; rend l'adresse de l'instruction suivante.
pub fn exec(c: &mut Cpu, i: &Insn, ea: u32) -> R<u32> {
    let next = c.eip.wrapping_add(i.len as u32);
    let v = i.vsize();
    let op = i.op;
    // Taille selon le bit bas du code opération.
    let bw = if op & 1 == 0 { 1 } else { v };
    let target = |t: u32| if i.o16 { t & 0xFFFF } else { t };
    if simd::is_simd(op) {
        simd::exec(c, i, ea)?;
        return Ok(next);
    }
    match op {
        0xD8..=0xDF => fpu::exec(c, i, ea)?,
        0x00..=0x3F if op & 7 < 6 => {
            let k = op as u32 >> 3;
            let cf = c.cf();
            match op & 7 {
                0 | 1 => {
                    let a = c.rm(i, ea, bw)?;
                    let (r, f) = alu(k, a, c.reg(i.reg(), bw), cf, bw);
                    if k != 7 {
                        c.set_rm(i, ea, bw, r)?;
                    }
                    c.set_arith(f);
                }
                2 | 3 => {
                    let b = c.rm(i, ea, bw)?;
                    let (r, f) = alu(k, c.reg(i.reg(), bw), b, cf, bw);
                    if k != 7 {
                        c.set_reg(i.reg(), bw, r);
                    }
                    c.set_arith(f);
                }
                _ => {
                    let (r, f) = alu(k, c.reg(EAX, bw), i.imm, cf, bw);
                    if k != 7 {
                        c.set_reg(EAX, bw, r);
                    }
                    c.set_arith(f);
                }
            }
        }
        0x06 | 0x0E | 0x16 | 0x1E | 0x1A0 | 0x1A8 => {
            let s = match op {
                0x1A0 => FS,
                0x1A8 => GS,
                _ => op as usize >> 3,
            };
            // L'emplacement de 4 octets n'est écrit que sur 16 bits par les processeurs récents ; le
            // Pentium III écrit 32 bits avec zéro en haut.
            c.push(v, c.seg[s] as u32)?;
        }
        0x07 | 0x17 | 0x1F | 0x1A1 | 0x1A9 => {
            let s = match op {
                0x1A1 => FS,
                0x1A9 => GS,
                _ => op as usize >> 3,
            };
            c.seg[s] = c.pop_n(v)? as u16;
        }
        0x27 | 0x2F => {
            let f = c.arith();
            let al = c.r[EAX] & 0xFF;
            let mut cf = f & CF;
            let mut af = 0;
            let mut r = al;
            let old_cf = cf;
            cf = 0;
            if al & 15 > 9 || f & AF != 0 {
                let t;
                if op == 0x27 {
                    r = al + 6;
                    t = (r > 0xFF) as u32;
                } else {
                    r = al.wrapping_sub(6);
                    t = (al < 6) as u32;
                }
                cf = old_cf | t;
                af = AF;
            }
            if al > 0x99 || old_cf != 0 {
                r = if op == 0x27 { r + 0x60 } else { r.wrapping_sub(0x60) };
                cf = 1;
            }
            let r = r & 0xFF;
            c.set_reg(EAX, 1, r);
            c.set_arith(szp(r, 1) | cf | af);
        }
        0x37 | 0x3F => {
            let f = c.arith();
            let ax = c.r[EAX] & 0xFFFF;
            let mut r = ax;
            let mut fl = 0;
            if ax & 15 > 9 || f & AF != 0 {
                r = if op == 0x37 { ax.wrapping_add(0x106) } else { ax.wrapping_sub(0x106) };
                fl = AF | CF;
            }
            r &= 0xFF0F;
            c.set_reg(EAX, 2, r);
            c.set_arith(f & (ZF | SF | PF | OF) | fl);
        }
        0x40..=0x4F => {
            let r = (op & 7) as usize;
            let (x, f) = alu(if op < 0x48 { 0 } else { 5 }, c.reg(r, v), 1, 0, v);
            let cf = c.cf();
            c.set_reg(r, v, x);
            c.set_arith(f & !CF | cf);
        }
        0x50..=0x57 => c.push(v, c.reg((op & 7) as usize, v))?,
        0x58..=0x5F => {
            let x = c.pop_n(v)?;
            c.set_reg((op & 7) as usize, v, x);
        }
        0x60 => {
            let sp = c.r[ESP];
            let base = sp.wrapping_sub(8 * v);
            c.pre_write(base, 8 * v)?;
            for k in 0..8u32 {
                let x = c.reg(k as usize, v);
                c.wr_n(sp.wrapping_sub((k + 1) * v), v, x)?;
            }
            c.r[ESP] = base;
        }
        0x61 => {
            let sp = c.r[ESP];
            let mut x = [0; 8];
            for k in 0..8u32 {
                x[7 - k as usize] = c.rd_n(sp.wrapping_add(k * v), v)?;
            }
            for k in 0..8 {
                if k != ESP {
                    c.set_reg(k, v, x[k]);
                }
            }
            c.r[ESP] = sp.wrapping_add(8 * v);
        }
        0x62 => {
            let x = sext(c.reg(i.reg(), v), v) as i32;
            let lo = sext(c.rd_n(ea, v)?, v) as i32;
            let hi = sext(c.rd_n(ea.wrapping_add(v), v)?, v) as i32;
            if x < lo || x > hi {
                return c.raise(EXC_BR);
            }
        }
        0x63 => {
            let a = c.rm(i, ea, 2)?;
            let b = c.reg(i.reg(), 2);
            let f = c.arith() & !ZF;
            if a & 3 < b & 3 {
                c.set_rm(i, ea, 2, a & !3 | b & 3)?;
                c.set_arith(f | ZF);
            } else {
                c.set_arith(f);
            }
        }
        0x68 | 0x6A => c.push(v, i.imm & mask(v))?,
        0x69 | 0x6B => {
            let a = c.rm(i, ea, v)?;
            let r = imul2(c, a, i.imm, v);
            c.set_reg(i.reg(), v, r);
        }
        0x6C..=0x6F | 0xA4..=0xA7 | 0xAA..=0xAF => string(c, i)?,
        0x70..=0x7F => {
            if cond(c.arith(), op as u32 & 15) {
                return Ok(target(next.wrapping_add(i.imm)));
            }
        }
        0x180..=0x18F => {
            if cond(c.arith(), op as u32 & 15) {
                return Ok(target(next.wrapping_add(i.imm)));
            }
        }
        0x80..=0x83 => {
            let a = c.rm(i, ea, bw)?;
            let (r, f) = alu(i.reg() as u32, a, i.imm, c.cf(), bw);
            if i.reg() != 7 {
                c.set_rm(i, ea, bw, r)?;
            }
            c.set_arith(f);
        }
        0x84 | 0x85 => {
            let a = c.rm(i, ea, bw)?;
            let f = alu(4, a, c.reg(i.reg(), bw), 0, bw).1;
            c.set_arith(f);
        }
        0x86 | 0x87 => {
            let a = c.rm(i, ea, bw)?;
            let b = c.reg(i.reg(), bw);
            c.set_rm(i, ea, bw, b)?;
            c.set_reg(i.reg(), bw, a);
        }
        0x88 | 0x89 => {
            let x = c.reg(i.reg(), bw);
            c.set_rm(i, ea, bw, x)?;
        }
        0x8A | 0x8B => {
            let x = c.rm(i, ea, bw)?;
            c.set_reg(i.reg(), bw, x);
        }
        0x8C => {
            let x = c.seg[i.reg()] as u32;
            if i.is_mem() {
                c.wr16(ea, x)?;
            } else {
                c.set_reg(i.rm(), v, x);
            }
        }
        0x8D => {
            let a = c.lea(i);
            c.set_reg(i.reg(), v, a);
        }
        0x8E => c.seg[i.reg()] = c.rm(i, ea, 2)? as u16,
        0x8F => {
            let x = c.rd_n(c.r[ESP], v)?;
            let old = c.r[ESP];
            c.r[ESP] = old.wrapping_add(v);
            if let Err(e) = c.set_rm(i, ea, v, x) {
                c.r[ESP] = old;
                return Err(e);
            }
        }
        0x90..=0x97 => {
            let r = (op & 7) as usize;
            let (a, b) = (c.reg(EAX, v), c.reg(r, v));
            c.set_reg(EAX, v, b);
            c.set_reg(r, v, a);
        }
        0x98 => {
            if i.o16 {
                let x = sext(c.r[EAX], 1);
                c.set_reg(EAX, 2, x);
            } else {
                c.r[EAX] = sext(c.r[EAX], 2);
            }
        }
        0x99 => {
            let s = if msb(c.reg(EAX, v), v) != 0 { !0 } else { 0 };
            c.set_reg(EDX, v, s);
        }
        0x9A => {
            let sp = c.r[ESP];
            c.pre_write(sp.wrapping_sub(2 * v), 2 * v)?;
            c.push(v, c.seg[CS] as u32)?;
            c.push(v, next)?;
            c.seg[CS] = i.imm2;
            return Ok(i.imm);
        }
        0x9B => {
            if c.fsw & fpu::SW_ES != 0 {
                return c.raise(EXC_MF);
            }
        }
        0x9C => c.push(v, c.flags())?,
        0x9D => {
            let f = c.pop_n(v)?;
            let keep = c.flags();
            // IOPL et VM inchangés ; RF effacé. IF suit (le noyau tourne en anneau 0).
            let f = if v == 2 { keep & 0xFFFF_0000 | f } else { f };
            c.set_flags(f & !0x3_3000 | keep & 0x3000);
        }
        0x9E => {
            let h = c.r[EAX] >> 8;
            let f = c.arith() & OF | h & (SF | ZF | AF | PF | CF);
            c.set_arith(f);
        }
        0x9F => {
            let f = c.arith() & 0xFF | 2;
            c.set_reg(4, 1, f);
        }
        0xA0 | 0xA1 => {
            let x = c.rd_n(ea, bw)?;
            c.set_reg(EAX, bw, x);
        }
        0xA2 | 0xA3 => c.wr_n(ea, bw, c.reg(EAX, bw))?,
        0xA8 | 0xA9 => {
            let f = alu(4, c.reg(EAX, bw), i.imm, 0, bw).1;
            c.set_arith(f);
        }
        0xB0..=0xB7 => c.set_reg((op & 7) as usize, 1, i.imm),
        0xB8..=0xBF => c.set_reg((op & 7) as usize, v, i.imm),
        0xC0 | 0xC1 | 0xD0..=0xD3 => {
            let a = c.rm(i, ea, bw)?;
            let n = match op {
                0xC0 | 0xC1 => i.imm,
                0xD0 | 0xD1 => 1,
                _ => c.r[ECX] & 0xFF,
            };
            let (r, f) = shift(i.reg() as u32, a, n, bw, c.arith());
            c.set_rm(i, ea, bw, r)?;
            c.set_arith(f);
        }
        0xC2 | 0xC3 => {
            let t = c.pop_n(v)?;
            c.r[ESP] = c.r[ESP].wrapping_add(i.imm);
            return Ok(t);
        }
        0xC4 | 0xC5 | 0x1B2 | 0x1B4 | 0x1B5 => {
            let o = c.rd_n(ea, v)?;
            let s = c.rd16(ea.wrapping_add(v))?;
            let seg = match op {
                0xC4 => ES,
                0xC5 => DS,
                0x1B2 => SS,
                0x1B4 => FS,
                _ => GS,
            };
            c.seg[seg] = s as u16;
            c.set_reg(i.reg(), v, o);
        }
        0xC6 | 0xC7 => c.set_rm(i, ea, bw, i.imm)?,
        0xC8 => {
            let level = i.imm2 & 31;
            let sp0 = c.r[ESP];
            c.push(v, c.reg(EBP, v))?;
            let frame = c.r[ESP];
            let mut go = || -> R<()> {
                if level > 0 {
                    for k in 1..level as u32 {
                        let x = c.rd_n(c.r[EBP].wrapping_sub(k * v), v)?;
                        c.push(v, x)?;
                    }
                    c.push(v, frame)?;
                }
                Ok(())
            };
            if let Err(e) = go() {
                c.r[ESP] = sp0;
                return Err(e);
            }
            c.r[ESP] = c.r[ESP].wrapping_sub(i.imm);
            c.set_reg(EBP, v, frame);
        }
        0xC9 => {
            let x = c.rd_n(c.r[EBP], v)?;
            c.r[ESP] = c.r[EBP].wrapping_add(v);
            c.set_reg(EBP, v, x);
        }
        0xCA | 0xCB => {
            let t = c.rd_n(c.r[ESP], v)?;
            let s = c.rd_n(c.r[ESP].wrapping_add(v), v)?;
            c.seg[CS] = s as u16;
            c.r[ESP] = c.r[ESP].wrapping_add(2 * v + i.imm);
            return Ok(t);
        }
        0xCC => return c.raise(EXC_BP),
        0xCD => return c.raise(EXC_INT | i.imm),
        0xCE => {
            if c.arith() & OF != 0 {
                return c.raise(EXC_OF);
            }
        }
        0xCF => {
            let t = c.rd_n(c.r[ESP], v)?;
            let s = c.rd_n(c.r[ESP].wrapping_add(v), v)?;
            let f = c.rd_n(c.r[ESP].wrapping_add(2 * v), v)?;
            c.r[ESP] = c.r[ESP].wrapping_add(3 * v);
            c.seg[CS] = s as u16;
            let f = if v == 2 { c.flags() & 0xFFFF_0000 | f } else { f };
            c.set_flags(f);
            return Ok(t);
        }
        0xD4 => {
            if i.imm == 0 {
                return c.raise(EXC_DE);
            }
            let al = c.r[EAX] & 0xFF;
            let r = al % i.imm;
            c.set_reg(EAX, 2, (al / i.imm) << 8 | r);
            c.set_arith(szp(r, 1));
        }
        0xD5 => {
            let ax = c.r[EAX];
            let r = (ax & 0xFF).wrapping_add((ax >> 8 & 0xFF) * i.imm) & 0xFF;
            c.set_reg(EAX, 2, r);
            c.set_arith(szp(r, 1));
        }
        0xD6 => {
            let x = if c.cf() != 0 { 0xFF } else { 0 };
            c.set_reg(EAX, 1, x);
        }
        0xD7 => {
            let mut a = c.r[EBX].wrapping_add(c.r[EAX] & 0xFF);
            if i.a16 {
                a &= 0xFFFF;
            }
            let x = c.rd8(a.wrapping_add(c.base_of(i.seg)))?;
            c.set_reg(EAX, 1, x);
        }
        0xE0..=0xE3 => {
            let cx = if i.a16 { c.r[ECX] & 0xFFFF } else { c.r[ECX] };
            let mut n = cx;
            if op != 0xE3 {
                n = cx.wrapping_sub(1) & if i.a16 { 0xFFFF } else { !0 };
                set16(&mut c.r[ECX], n, i.a16);
            }
            let z = c.arith() & ZF != 0;
            let t = match op {
                0xE0 => n != 0 && !z,
                0xE1 => n != 0 && z,
                0xE2 => n != 0,
                _ => n == 0,
            };
            if t {
                return Ok(target(next.wrapping_add(i.imm)));
            }
        }
        0xE4 | 0xE5 => {
            let x = c.mem.port_in(i.imm as u16, bw);
            c.set_reg(EAX, bw, x);
        }
        0xE6 | 0xE7 => {
            let x = c.reg(EAX, bw);
            c.mem.port_out(i.imm as u16, bw, x);
        }
        0xEC | 0xED => {
            let x = c.mem.port_in(c.r[EDX] as u16, bw);
            c.set_reg(EAX, bw, x);
        }
        0xEE | 0xEF => {
            let x = c.reg(EAX, bw);
            let p = c.r[EDX] as u16;
            c.mem.port_out(p, bw, x);
        }
        0xE8 => {
            c.push(v, next & mask(v))?;
            return Ok(target(next.wrapping_add(i.imm)));
        }
        0xE9 | 0xEB => return Ok(target(next.wrapping_add(i.imm))),
        0xEA => {
            c.seg[CS] = i.imm2;
            return Ok(i.imm);
        }
        0xF1 => return c.raise(EXC_DB),
        0xF4 => return c.raise(super::EXC_INT | 0x1F4),
        0xF5 => {
            let f = c.arith() ^ CF;
            c.set_arith(f);
        }
        0xF8 | 0xF9 => {
            let f = c.arith() & !CF | (op & 1) as u32;
            c.set_arith(f);
        }
        0xFA => c.eflags &= !IF,
        0xFB => c.eflags |= IF,
        0xFC => c.eflags &= !DF,
        0xFD => c.eflags |= DF,
        0xF6 | 0xF7 => grp3(c, i, ea, bw)?,
        0xFE | 0xFF => match i.reg() {
            0 | 1 => {
                let a = c.rm(i, ea, bw)?;
                let (r, f) = alu(if i.reg() == 0 { 0 } else { 5 }, a, 1, 0, bw);
                let cf = c.cf();
                c.set_rm(i, ea, bw, r)?;
                c.set_arith(f & !CF | cf);
            }
            2 => {
                let t = c.rm(i, ea, v)?;
                c.push(v, next & mask(v))?;
                return Ok(t);
            }
            4 => return c.rm(i, ea, v),
            3 | 5 => {
                let t = c.rd_n(ea, v)?;
                let s = c.rd16(ea.wrapping_add(v))?;
                if i.reg() == 3 {
                    let sp = c.r[ESP];
                    c.pre_write(sp.wrapping_sub(2 * v), 2 * v)?;
                    c.push(v, c.seg[CS] as u32)?;
                    c.push(v, next)?;
                }
                c.seg[CS] = s as u16;
                return Ok(t);
            }
            _ => {
                let x = c.rm(i, ea, v)?;
                c.push(v, x)?;
            }
        },
        // --- Carte 0F ---
        0x100 => match i.reg() {
            0 | 1 => c.set_rm(i, ea, if i.is_mem() { 2 } else { v }, 0)?,
            2 | 3 => {
                c.rm(i, ea, 2)?;
            }
            _ => {
                // VERR, VERW : tout segment non nul est accessible.
                let s = c.rm(i, ea, 2)?;
                let f = c.arith() & !ZF | if s & !3 != 0 { ZF } else { 0 };
                c.set_arith(f);
            }
        },
        0x101 => match i.reg() {
            0 | 1 => {
                c.pre_write(ea, 6)?;
                c.wr16(ea, if i.reg() == 0 { 0x3F } else { 0x7FF })?;
                c.wr32(ea.wrapping_add(2), 0)?;
            }
            2 | 3 => {
                c.rd32(ea)?;
            }
            4 => {
                let x = c.cr[0];
                c.set_rm(i, ea, if i.is_mem() { 2 } else { v }, x)?;
            }
            6 => {
                let x = c.rm(i, ea, 2)?;
                c.cr[0] = c.cr[0] & !0xE | x & 0xF;
            }
            _ => {}
        },
        0x102 | 0x103 => {
            let s = c.rm(i, ea, 2)?;
            let ok = s & !3 != 0;
            if ok {
                c.set_reg(i.reg(), v, if op == 0x102 { 0x00CF_9300 } else { 0xFFFF_FFFF });
            }
            let f = c.arith() & !ZF | if ok { ZF } else { 0 };
            c.set_arith(f);
        }
        0x106 => c.cr[0] &= !8,
        0x108 | 0x109 | 0x10D | 0x118..=0x11F => {}
        0x120 => c.r[i.rm()] = c.cr[i.reg().min(4)],
        0x122 => c.cr[i.reg().min(4)] = c.r[i.rm()],
        0x121 => c.r[i.rm()] = if i.reg() >= 6 { 0x400 } else { 0 },
        0x123 => {}
        0x130 => {}
        0x131 => {
            let t = c.cycles();
            c.r[EAX] = t as u32;
            c.r[EDX] = (t >> 32) as u32;
        }
        0x132 | 0x133 => {
            c.r[EAX] = 0;
            c.r[EDX] = 0;
        }
        0x140..=0x14F => {
            let x = c.rm(i, ea, v)?;
            if cond(c.arith(), op as u32 & 15) {
                c.set_reg(i.reg(), v, x);
            }
        }
        0x190..=0x19F => {
            let x = cond(c.arith(), op as u32 & 15) as u32;
            c.set_rm(i, ea, 1, x)?;
        }
        0x1A2 => {
            let (a, b, cx, d) = cpuid(c.r[EAX]);
            c.r[EAX] = a;
            c.r[EBX] = b;
            c.r[ECX] = cx;
            c.r[EDX] = d;
        }
        0x1A3 | 0x1AB | 0x1B3 | 0x1BB | 0x1BA => {
            let (k, off) = if op == 0x1BA { (i.reg() as u32 & 3, i.imm & (8 * v - 1)) } else { (op as u32 >> 3 & 3, c.reg(i.reg(), v)) };
            let mut at = ea;
            let bit = off & (8 * v - 1);
            if op != 0x1BA && i.is_mem() {
                let s = sext(off, v) as i32 >> if v == 4 { 5 } else { 4 };
                at = ea.wrapping_add((s as u32).wrapping_mul(v));
            }
            let a = c.rm(i, at, v)?;
            let f = c.arith() & !CF | (a >> bit & 1);
            let m = 1 << bit;
            match k {
                1 => c.set_rm(i, at, v, a | m)?,
                2 => c.set_rm(i, at, v, a & !m)?,
                3 => c.set_rm(i, at, v, a ^ m)?,
                _ => {}
            }
            c.set_arith(f);
        }
        0x1A4 | 0x1A5 | 0x1AC | 0x1AD => {
            let a = c.rm(i, ea, v)?;
            let n = if op & 1 == 0 { i.imm } else { c.r[ECX] & 0xFF };
            let (r, f) = shift_double(op < 0x1A8, a, c.reg(i.reg(), v), n, v, c.arith());
            c.set_rm(i, ea, v, r)?;
            c.set_arith(f);
        }
        0x1AF => {
            let b = c.rm(i, ea, v)?;
            let r = imul2(c, c.reg(i.reg(), v), b, v);
            c.set_reg(i.reg(), v, r);
        }
        0x1B0 | 0x1B1 => {
            let a = c.rm(i, ea, bw)?;
            let acc = c.reg(EAX, bw);
            let f = alu(7, acc, a, 0, bw).1;
            if a == acc {
                let x = c.reg(i.reg(), bw);
                c.set_rm(i, ea, bw, x)?;
            } else {
                // La destination est réécrite telle quelle.
                c.set_rm(i, ea, bw, a)?;
                c.set_reg(EAX, bw, a);
            }
            c.set_arith(f);
        }
        0x1B6 | 0x1B7 | 0x1BE | 0x1BF => {
            let s = if op & 1 == 0 { 1 } else { 2 };
            let x = c.rm(i, ea, s)?;
            c.set_reg(i.reg(), v, if op < 0x1B8 { x } else { sext(x, s) });
        }
        0x1BC | 0x1BD => {
            let x = c.rm(i, ea, v)?;
            if x != 0 {
                let r = if op == 0x1BC { x.trailing_zeros() } else { 31 - x.leading_zeros() };
                c.set_reg(i.reg(), v, r);
            }
            c.set_arith(szp(x, v));
        }
        0x1C0 | 0x1C1 => {
            let a = c.rm(i, ea, bw)?;
            let (r, f) = alu(0, a, c.reg(i.reg(), bw), 0, bw);
            if i.is_mem() {
                c.wr_n(ea, bw, r)?;
                c.set_reg(i.reg(), bw, a);
            } else {
                c.set_reg(i.reg(), bw, a);
                c.set_reg(i.rm(), bw, r);
            }
            c.set_arith(f);
        }
        0x1C7 => {
            let x = c.rd64(ea)?;
            let d = c.r[EAX] as u64 | (c.r[EDX] as u64) << 32;
            let f = c.arith();
            if x == d {
                let n = c.r[EBX] as u64 | (c.r[ECX] as u64) << 32;
                c.wr64(ea, n)?;
                c.set_arith(f | ZF);
            } else {
                c.wr64(ea, x)?;
                c.r[EAX] = x as u32;
                c.r[EDX] = (x >> 32) as u32;
                c.set_arith(f & !ZF);
            }
        }
        0x1C8..=0x1CF => {
            let r = (op & 7) as usize;
            if i.o16 {
                // BSWAP 16 bits : indéfini ; zéro comme les processeurs courants.
                c.set_reg(r, 2, 0);
            } else {
                c.r[r] = c.r[r].swap_bytes();
            }
        }
        OP_UD => return c.raise(EXC_UD),
        _ => return c.raise(EXC_UD),
    }
    Ok(next)
}

fn imul2(c: &mut Cpu, a: u32, b: u32, v: u32) -> u32 {
    let p = sext(a, v) as i32 as i64 * sext(b, v) as i32 as i64;
    let r = p as u32 & mask(v);
    let over = p != sext(r, v) as i32 as i64;
    c.set_arith(szp(r, v) | if over { CF | OF } else { 0 });
    r
}

fn grp3(c: &mut Cpu, i: &Insn, ea: u32, s: u32) -> R<()> {
    let a = c.rm(i, ea, s)?;
    let bits = 8 * s;
    match i.reg() {
        0 | 1 => {
            let f = alu(4, a, i.imm, 0, s).1;
            c.set_arith(f);
        }
        2 => c.set_rm(i, ea, s, !a)?,
        3 => {
            let (r, f) = alu(5, 0, a, 0, s);
            c.set_rm(i, ea, s, r)?;
            c.set_arith(f);
        }
        k @ (4 | 5) => {
            let x = c.reg(EAX, s);
            let p: u64 = if k == 4 { x as u64 * a as u64 } else { (sext(x, s) as i32 as i64 * sext(a, s) as i32 as i64) as u64 };
            let lo = p as u32 & mask(s);
            let hi = (p >> bits) as u32 & mask(s);
            let over = if k == 4 { hi != 0 } else { p as i64 != sext(lo, s) as i32 as i64 };
            if s == 1 {
                c.set_reg(EAX, 2, p as u32);
            } else {
                c.set_reg(EAX, s, lo);
                c.set_reg(EDX, s, hi);
            }
            c.set_arith(szp(lo, s) | if over { CF | OF } else { 0 });
        }
        k => {
            if a == 0 {
                return c.raise(EXC_DE);
            }
            let n: u64 = match s {
                1 => c.reg(EAX, 2) as u64,
                2 => c.reg(EAX, 2) as u64 | (c.reg(EDX, 2) as u64) << 16,
                _ => c.r[EAX] as u64 | (c.r[EDX] as u64) << 32,
            };
            let (q, r);
            if k == 6 {
                let qq = n / a as u64;
                if qq > mask(s) as u64 {
                    return c.raise(EXC_DE);
                }
                q = qq as u32;
                r = (n % a as u64) as u32;
            } else {
                let n = match s {
                    1 => n as u16 as i16 as i64,
                    2 => n as u32 as i32 as i64,
                    _ => n as i64,
                };
                let d = sext(a, s) as i32 as i64;
                let qq = n.wrapping_div(d);
                if n == i64::MIN && d == -1 || qq != sext(qq as u32 & mask(s), s) as i32 as i64 {
                    return c.raise(EXC_DE);
                }
                q = qq as u32;
                r = n.wrapping_rem(d) as u32;
            }
            if s == 1 {
                c.set_reg(EAX, 2, (r & 0xFF) << 8 | q & 0xFF);
            } else {
                c.set_reg(EAX, s, q);
                c.set_reg(EDX, s, r);
            }
        }
    }
    Ok(())
}

/// CPUID d'un Pentium III Coppermine à 128 Ko de cache secondaire (Xbox).
pub fn cpuid(leaf: u32) -> (u32, u32, u32, u32) {
    match leaf {
        0 => (2, 0x756E_6547, 0x6C65_746E, 0x4965_6E69),
        1 => (0x68A, 2, 0, 0x0383_F9FF),
        _ => (0x0302_0101, 0, 0, 0x0C04_0841),
    }
}
