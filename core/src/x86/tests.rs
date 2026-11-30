//! Essais : chaque forme d'instruction, opérandes au hasard, exécutée par le processeur du PC (mode 32 bits),
//! par l'interpréteur et par le code traduit ; registres, drapeaux, x87/MMX/SSE et mémoire comparés.
use super::decode::{decode, Insn, OP_UD};
use super::native::{self, Native, State, BASE, DATA, DATA_LEN};
use super::*;
use std::collections::BTreeMap;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn u32(&mut self) -> u32 {
        (self.next() >> 32) as u32
    }
    pub fn below(&mut self, n: u32) -> u32 {
        ((self.u32() as u64 * n as u64) >> 32) as u32
    }
    /// Valeur souvent aux limites.
    pub fn val(&mut self) -> u32 {
        const E: [u32; 16] = [0, 1, 2, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFE, 0xFFFF_FFFF, 0x5555_5555];
        match self.below(4) {
            0 => E[self.below(16) as usize],
            1 => self.u32() >> self.below(32),
            _ => self.u32(),
        }
    }
    fn f32(&mut self) -> u32 {
        match self.below(8) {
            0 => [0, 1 << 31, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x7F80_0001, 0xFFC1_2345, 1, 0x8000_0001, 0x7F_FFFF, 0x80_0000, 0x7F7F_FFFF, 0x3F80_0000, 0xBF80_0000, 0x4F00_0000, 0xCF00_0000][self.below(16) as usize],
            1 => self.u32(),
            2 => ((self.below(2000) as i32 - 1000) as f32).to_bits(),
            3 => ((self.below(2000) as i32 - 1000) as f32 * 0.5).to_bits(),
            _ => ((self.below(2) << 31) | ((127 - 20 + self.below(40)) << 23)) | (self.u32() & 0x7F_FFFF),
        }
    }
    fn f64(&mut self) -> u64 {
        match self.below(8) {
            0 => [0u64, 1 << 63, 0x7FF << 52, 0xFFF << 52, 0x7FF8 << 48, 0x7FF0_0000_0000_0001, 1, 1 << 52, 0x7FEF_FFFF_FFFF_FFFF, 0x3FF0 << 48][self.below(10) as usize],
            1 => self.next(),
            2 => ((self.below(2000) as i32 - 1000) as f64).to_bits(),
            3 => (f32::from_bits(self.f32()) as f64).to_bits(),
            _ => ((self.below(2) as u64) << 63) | ((1023 - 20 + self.below(40)) as u64) << 52 | (self.next() & ((1 << 52) - 1)),
        }
    }
    fn f80(&mut self) -> soft::F80 {
        let mut e = soft::Env::exact();
        match self.below(10) {
            0 => {
                let s = (self.below(2) as u16) << 15;
                let t = [(0, 0), (1 << 63, 0x7FFF), (3 << 62, 0x7FFF), (1 << 63 | 5, 0x7FFF), (1, 0), (1 << 63, 0), (1 << 62, 5), (1 << 63, 1), (!0, 0x7FFE), (1 << 63, 0x3FFF), (3 << 62 | 77, 0x7FFF), (1 << 62, 0x7FFF)];
                let (m, x) = t[self.below(12) as usize];
                soft::F80 { m, e: x | s }
            }
            1 => soft::F80 { m: self.next(), e: self.u32() as u16 },
            2 => soft::F80 { m: self.next() | 1 << 63, e: (self.u32() as u16 & 0x8000) | (16383 + self.below(140) as u16 - 70) },
            3 => soft::F80::from_i64(self.next() as i64 >> self.below(64)),
            4 | 5 => soft::F80::from_f32_raw(self.f32(), &mut e),
            _ => soft::F80::from_f64_raw(self.f64(), &mut e),
        }
    }
}

pub struct Bench {
    pub nat: Native,
    pub cpu: Box<Cpu>,
    /// Données avant l'instruction.
    pub mem: Vec<u8>,
    pub eng: super::engine::Engine,
}

impl Bench {
    pub fn new() -> Bench {
        let nat = native::open();
        let mut cpu = Cpu::new(0x40000);
        cpu.mem.map(BASE, 0, 0x20, true);
        let eng = super::engine::Engine::new(&mut cpu, None, 0).unwrap();
        Bench { nat, cpu, mem: vec![0; DATA_LEN], eng }
    }
    fn data(&mut self) -> &mut [u8] {
        let o = (DATA - BASE) as usize;
        &mut self.cpu.mem.ram[o..o + DATA_LEN]
    }
    pub fn load_state(&mut self, s: &State) {
        let c = &mut *self.cpu;
        c.r = s.r;
        c.set_flags(s.flags);
        c.fdbl = 0;
        let w = |o: usize| u16::from_le_bytes([s.fx[o], s.fx[o + 1]]) as u32;
        c.fcw = w(0);
        c.ftop = w(2) >> 11 & 7;
        c.fsw = w(2) & 0xC7FF;
        c.fvalid = w(4) & 0xFF;
        c.mxcsr = u32::from_le_bytes(s.fx[24..28].try_into().unwrap());
        for k in 0..8usize {
            let p = (c.ftop as usize + k) & 7;
            c.fm[p] = u64::from_le_bytes(s.fx[32 + 16 * k..40 + 16 * k].try_into().unwrap());
            c.fe[p] = w(40 + 16 * k) as u16;
            for j in 0..4 {
                c.xmm[k][j] = u32::from_le_bytes(s.fx[160 + 16 * k + 4 * j..164 + 16 * k + 4 * j].try_into().unwrap());
            }
        }
    }
    pub fn read_state(&mut self) -> State {
        let c = &mut *self.cpu;
        c.f_materialize();
        let mut fx = vec![0; 512];
        fx[0..2].copy_from_slice(&(c.fcw as u16).to_le_bytes());
        fx[2..4].copy_from_slice(&(c.fsw_full() as u16).to_le_bytes());
        fx[4] = c.fvalid as u8;
        fx[24..28].copy_from_slice(&c.mxcsr.to_le_bytes());
        for k in 0..8usize {
            let p = (c.ftop as usize + k) & 7;
            fx[32 + 16 * k..40 + 16 * k].copy_from_slice(&c.fm[p].to_le_bytes());
            fx[40 + 16 * k..42 + 16 * k].copy_from_slice(&c.fe[p].to_le_bytes());
            for j in 0..4 {
                fx[160 + 16 * k + 4 * j..164 + 16 * k + 4 * j].copy_from_slice(&c.xmm[k][j].to_le_bytes());
            }
        }
        State { r: c.r, flags: c.flags(), fx }
    }
}

/// Drapeaux que l'instruction laisse indéfinis.
fn undefined(i: &Insn, s: &State) -> u32 {
    let cl = s.r[ECX] & 31;
    let size = if i.op & 1 == 0 { 1 } else { i.vsize() };
    match i.op {
        0xC0 | 0xC1 | 0xD0..=0xD3 => {
            let n = match i.op {
                0xC0 | 0xC1 => i.imm & 31,
                0xD0 | 0xD1 => 1,
                _ => cl,
            };
            if n == 0 {
                return 0;
            }
            let mut u = if n != 1 { OF } else { 0 };
            if i.reg() >= 4 {
                u |= AF;
                if n >= 8 * size {
                    u |= CF;
                }
            }
            u
        }
        0x1A4 | 0x1A5 | 0x1AC | 0x1AD => {
            let n = if i.op & 1 == 0 { i.imm & 31 } else { cl };
            if n == 0 {
                0
            } else if n > 8 * i.vsize() {
                ARITH
            } else {
                AF | if n != 1 { OF } else { 0 }
            }
        }
        0x69 | 0x6B | 0x1AF => SF | ZF | AF | PF,
        0xF6 | 0xF7 if i.reg() >= 6 => ARITH,
        0xF6 | 0xF7 if i.reg() >= 4 => SF | ZF | AF | PF,
        0xF6 | 0xF7 if i.reg() < 2 => AF,
        0x08..=0x0D | 0x20..=0x25 | 0x30..=0x35 | 0x84 | 0x85 | 0xA8 | 0xA9 => AF,
        0x80..=0x83 if matches!(i.reg(), 1 | 4 | 6) => AF,
        0x27 | 0x2F => OF,
        0x37 | 0x3F => OF | SF | ZF | PF,
        0xD4 | 0xD5 => OF | AF | CF,
        0x1BC | 0x1BD => ARITH & !ZF,
        0x1A3 | 0x1AB | 0x1B3 | 0x1BB | 0x1BA => OF | SF | AF | PF,
        _ => 0,
    }
}

/// Compare deux états ; `fpu_mask` : bits du mot d'état x87 comparés.
pub fn diff(a: &State, b: &State, flag_mask: u32, sw_mask: u16, mxcsr_mask: u32, ulp: u64) -> Option<String> {
    const N: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];
    for k in 0..8 {
        if a.r[k] != b.r[k] {
            return Some(format!("{} {:08x} au lieu de {:08x}", N[k], b.r[k], a.r[k]));
        }
    }
    if (a.flags ^ b.flags) & flag_mask != 0 {
        return Some(format!("drapeaux {:03x} au lieu de {:03x}", b.flags & flag_mask, a.flags & flag_mask));
    }
    let w = |s: &State, o: usize| u16::from_le_bytes([s.fx[o], s.fx[o + 1]]);
    if w(a, 0) != w(b, 0) {
        return Some(format!("fcw {:04x} au lieu de {:04x}", w(b, 0), w(a, 0)));
    }
    if (w(a, 2) ^ w(b, 2)) & sw_mask != 0 {
        return Some(format!("fsw {:04x} au lieu de {:04x}", w(b, 2), w(a, 2)));
    }
    if a.fx[4] != b.fx[4] {
        return Some(format!("ftw {:02x} au lieu de {:02x}", b.fx[4], a.fx[4]));
    }
    let top = w(a, 2) >> 11 & 7;
    for k in 0..8usize {
        // Le contenu d'un registre vide n'est pas comparé en x87.
        let (ma, mb) = (u64::from_le_bytes(a.fx[32 + 16 * k..40 + 16 * k].try_into().unwrap()), u64::from_le_bytes(b.fx[32 + 16 * k..40 + 16 * k].try_into().unwrap()));
        let (ea, eb) = (w(a, 40 + 16 * k), w(b, 40 + 16 * k));
        let p = (top as usize + k) & 7;
        if a.fx[4] >> p & 1 != 0 && (ea != eb || ma.abs_diff(mb) > ulp) && !(ulp > 0 && ea.abs_diff(eb) == 1 && (ma == !0 || mb == !0 || ma == 1 << 63 || mb == 1 << 63)) {
            return Some(format!("st{k} {eb:04x}:{mb:016x} au lieu de {ea:04x}:{ma:016x}"));
        }
    }
    let m = |s: &State| u32::from_le_bytes(s.fx[24..28].try_into().unwrap());
    if (m(a) ^ m(b)) & mxcsr_mask != 0 {
        return Some(format!("mxcsr {:04x} au lieu de {:04x}", m(b), m(a)));
    }
    for k in 0..8usize {
        let r = 160 + 16 * k..176 + 16 * k;
        if a.fx[r.clone()] != b.fx[r.clone()] {
            return Some(format!("xmm{k} {:02x?} au lieu de {:02x?}", &b.fx[r.clone()], &a.fx[r]));
        }
    }
    None
}

/// Octets d'une forme : préfixes, code opération (0x100 | x : carte 0F), contraintes sur ModRM.
#[derive(Clone)]
pub struct Form {
    pub family: &'static str,
    pub op: u16,
    /// Champ reg imposé.
    pub reg: Option<u8>,
    /// ModRM imposé (x87 entre registres).
    pub modrm: Option<u8>,
    pub o16: bool,
    pub rep: u8,
    /// 0 : registre ou mémoire ; 1 : mémoire seule ; 2 : registre seul.
    pub kind: u8,
}

pub fn forms() -> Vec<Form> {
    let mut v = Vec::new();
    let mut add = |family: &'static str, op: u16, reg: Option<u8>, o16: bool, kind: u8| v.push(Form { family, op, reg, modrm: None, o16, rep: 0, kind });
    for o16 in [false, true] {
        for op in 0..0x40u16 {
            if op & 7 < 6 && !(o16 && op & 1 == 0) {
                add("arithmétique et logique", op, None, o16, 0);
            }
        }
        for op in [0x80, 0x81, 0x82, 0x83] {
            for r in 0..8 {
                if !(o16 && op & 1 == 0) {
                    add("arithmétique et logique", op, Some(r), o16, 0);
                }
            }
        }
        for op in 0x40..0x50 {
            add("INC/DEC/NEG/NOT", op, None, o16, 0);
        }
        for r in 0..2 {
            add("INC/DEC/NEG/NOT", 0xFE, Some(r), o16, 0);
            add("INC/DEC/NEG/NOT", 0xFF, Some(r), o16, 0);
        }
        for r in 2..4 {
            add("INC/DEC/NEG/NOT", 0xF6, Some(r), o16, 0);
            add("INC/DEC/NEG/NOT", 0xF7, Some(r), o16, 0);
        }
        for op in [0x84, 0x85, 0xA8, 0xA9] {
            add("TEST", op, None, o16, 0);
        }
        for r in 0..2 {
            add("TEST", 0xF6, Some(r), o16, 0);
            add("TEST", 0xF7, Some(r), o16, 0);
        }
        for op in [0x86, 0x87, 0x88, 0x89, 0x8A, 0x8B, 0xA0, 0xA1, 0xA2, 0xA3] {
            add("MOV/XCHG", op, None, o16, 0);
        }
        add("MOV/XCHG", 0xC6, Some(0), o16, 0);
        add("MOV/XCHG", 0xC7, Some(0), o16, 0);
        for op in (0x90..0x98).chain(0xB0..0xC0) {
            add("MOV/XCHG", op, None, o16, 0);
        }
        add("LEA", 0x8D, None, o16, 1);
        for op in [0x98, 0x99] {
            add("CBW/CWD", op, None, o16, 0);
        }
        for op in 0x50..0x60 {
            add("pile", op, None, o16, 0);
        }
        for op in [0x68, 0x6A, 0x60, 0x61, 0x9C, 0x9D, 0xC8, 0xC9] {
            add("pile", op, None, o16, 0);
        }
        add("pile", 0x8F, Some(0), o16, 0);
        add("pile", 0xFF, Some(6), o16, 0);
        for op in [0x69, 0x6B, 0x1AF] {
            add("IMUL", op, None, o16, 0);
        }
        for r in 4..8 {
            add("MUL/DIV", 0xF6, Some(r), o16, 0);
            add("MUL/DIV", 0xF7, Some(r), o16, 0);
        }
        for op in [0xC0, 0xC1, 0xD0, 0xD1, 0xD2, 0xD3] {
            for r in 0..8 {
                add("décalages et rotations", op, Some(r), o16, 0);
            }
        }
        for op in [0x1A4, 0x1A5, 0x1AC, 0x1AD] {
            add("SHLD/SHRD", op, None, o16, 0);
        }
        for op in [0x1A3, 0x1AB, 0x1B3, 0x1BB] {
            add("bits", op, None, o16, 0);
        }
        for r in 4..8 {
            add("bits", 0x1BA, Some(r), o16, 0);
        }
        for op in [0x1BC, 0x1BD] {
            add("bits", op, None, o16, 0);
        }
        for op in 0x140..0x150 {
            add("CMOV", op, None, o16, 0);
        }
        for op in [0x1B6, 0x1B7, 0x1BE, 0x1BF] {
            add("MOVZX/MOVSX", op, None, o16, 0);
        }
        for op in [0x1B0, 0x1B1, 0x1C0, 0x1C1] {
            add("CMPXCHG/XADD/BSWAP", op, None, o16, 0);
        }
        add("BOUND", 0x62, None, o16, 1);
        for op in [0xA4, 0xA5, 0xA6, 0xA7, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF] {
            add("chaînes", op, None, o16, 0);
        }
    }
    for op in 0x1C8..0x1D0 {
        add("CMPXCHG/XADD/BSWAP", op, None, false, 0);
    }
    add("CMPXCHG/XADD/BSWAP", 0x1C7, Some(1), false, 1);
    for op in 0x190..0x1A0 {
        add("SETcc", op, None, false, 0);
    }
    for op in [0x27, 0x2F, 0x37, 0x3F, 0xD4, 0xD5] {
        add("BCD", op, None, false, 0);
    }
    for op in [0x9E, 0x9F, 0xF5, 0xF8, 0xF9, 0xFC, 0xFD, 0xD6] {
        add("drapeaux (LAHF, SAHF, CLC, SALC…)", op, None, false, 0);
    }
    add("XLAT, ARPL", 0xD7, None, false, 0);
    add("XLAT, ARPL", 0x63, None, false, 0);
    for op in (0x70..0x80).chain(0x180..0x190).chain(0xE0..0xE4) {
        add("sauts conditionnels, LOOP", op, None, false, 0);
    }
    // x87
    for op in 0xD8..0xE0 {
        for r in 0..8 {
            add("x87 mémoire", op, Some(r), false, 1);
        }
    }
    for r in [4, 6] {
        add("x87 mémoire", 0xD9, Some(r), true, 1);
        add("x87 mémoire", 0xDD, Some(r), true, 1);
    }
    for op in 0xD8..0xE0u16 {
        for m in 0xC0..=0xFFu8 {
            let trans = op == 0xD9 && matches!(m, 0xF0..=0xF3 | 0xF9 | 0xFB | 0xFE | 0xFF);
            v.push(Form { family: if trans { "x87 transcendantes" } else { "x87 registres" }, op, reg: None, modrm: Some(m), o16: false, rep: 0, kind: 2 });
        }
    }
    // MMX et SSE
    for op in (0x160..0x16C).chain([0x16E, 0x16F, 0x170, 0x174, 0x175, 0x176, 0x177, 0x17E, 0x17F, 0x1C4, 0x1C5, 0x1D7, 0x1E7, 0x1F7]).chain(0x1D1..0x1FF) {
        v.push(Form { family: "MMX", op, reg: None, modrm: None, o16: false, rep: 0, kind: 0 });
    }
    for op in [0x171, 0x172, 0x173] {
        for r in [2, 4, 6] {
            v.push(Form { family: "MMX", op, reg: Some(r), modrm: None, o16: false, rep: 0, kind: 2 });
        }
    }
    for rep in [0, 0xF3] {
        for op in (0x110..0x118).chain(0x128..0x130).chain(0x150..0x160).chain([0x1C2, 0x1C6]) {
            let fam = match op {
                0x152 | 0x153 => "SSE RCP/RSQRT (approximations)",
                0x12A | 0x12C | 0x12D => "SSE conversions",
                0x151 | 0x158 | 0x159 | 0x15C..=0x15F => "SSE arithmétique",
                0x1C2 | 0x12E | 0x12F => "SSE comparaisons",
                _ => "SSE transferts et logique",
            };
            v.push(Form { family: fam, op, reg: None, modrm: None, o16: false, rep, kind: 0 });
        }
    }
    for r in 0..8 {
        v.push(Form { family: "FXSAVE, MXCSR", op: 0x1AE, reg: Some(r), modrm: None, o16: false, rep: 0, kind: 0 });
    }
    v
}

/// Octets au hasard pour une forme ; None si la combinaison n'existe pas.
pub fn encode(f: &Form, rng: &mut Rng) -> Option<(Vec<u8>, Insn)> {
    let mut b = Vec::new();
    if f.o16 {
        b.push(0x66);
    }
    let string = matches!(f.op, 0xA4..=0xA7 | 0xAA..=0xAF);
    if string {
        match rng.below(3) {
            0 => b.push(0xF3),
            1 => b.push(0xF2),
            _ => {}
        }
    }
    if f.op == 0x8D && rng.below(3) == 0 {
        b.push(0x67);
    }
    if f.rep != 0 {
        b.push(f.rep);
    }
    if f.op >= 0x100 {
        b.push(0x0F);
    }
    b.push(f.op as u8);
    for _ in 0..12 {
        b.push(rng.u32() as u8);
    }
    let at = b.len() - 12;
    let mut probe = |b: &Vec<u8>| decode(0, &mut |a| Ok(b.get(a as usize).copied().unwrap_or(0))).unwrap();
    let i = probe(&b);
    if let Some(m) = f.modrm {
        b[at] = m;
    } else if i.has_modrm {
        if let Some(r) = f.reg {
            b[at] = b[at] & 0xC7 | r << 3;
        }
        match f.kind {
            1 if b[at] >= 0xC0 => b[at] &= 0x3F,
            2 => b[at] |= 0xC0,
            _ => {}
        }
    }
    let i = probe(&b);
    if i.op == OP_UD {
        return None;
    }
    b.truncate(i.len as usize);
    Some((b, i))
}

fn mem_len(i: &Insn) -> u32 {
    match i.op {
        0x1AE if i.reg() < 2 => 512,
        0xDD if matches!(i.reg(), 4 | 6) => 108,
        0xD9 if matches!(i.reg(), 4 | 6) => 28,
        op if op >= 0x100 => 16,
        _ => 12,
    }
}

impl Bench {
    /// État au hasard, adresses de l'instruction ramenées dans les données. None : impossible.
    pub fn setup(&mut self, b: &mut Vec<u8>, i: &mut Insn, rng: &mut Rng, fam: &str) -> Option<State> {
        let mut s = State { r: [0; 8], flags: 0x202, fx: vec![0; 512] };
        for r in s.r.iter_mut() {
            *r = rng.val();
        }
        let mid = DATA + 0x800 + rng.below(0x1000 / 4) * 4;
        s.r[ESP] = mid;
        if i.op == 0xC9 || i.op == 0xC8 || rng.below(4) == 0 {
            s.r[EBP] = DATA + 0x400 + rng.below(0x800);
        }
        s.flags |= rng.u32() & (ARITH | DF);
        // Données : valeurs au hasard, entières ou réelles.
        let style = rng.below(3);
        let mut k = 0;
        while k < DATA_LEN {
            let n = match style {
                0 => {
                    self.mem[k..k + 4].copy_from_slice(&rng.f32().to_le_bytes());
                    4
                }
                1 => {
                    self.mem[k..k + 8].copy_from_slice(&rng.f64().to_le_bytes());
                    8
                }
                _ => {
                    self.mem[k..k + 4].copy_from_slice(&rng.val().to_le_bytes());
                    4
                }
            };
            k += n;
        }
        // x87 / SSE
        let fpu = fam.starts_with("x87") || fam == "MMX" || fam.starts_with("SSE") || fam.starts_with("FX");
        if fpu {
            let masks = if rng.below(6) == 0 && !fam.starts_with("SSE") { rng.below(64) } else { 0x3F };
            let cw = 0x40 | masks | [0, 2, 3, 2][rng.below(4) as usize] << 8 | if rng.below(2) == 0 { 0 } else { rng.below(4) << 10 };
            let top = rng.below(8);
            let sw = (rng.u32() & 0x4700) | top << 11 | if masks == 0x3F { rng.u32() & 0x7F } else { 0 };
            s.fx[0..2].copy_from_slice(&(cw as u16).to_le_bytes());
            s.fx[2..4].copy_from_slice(&(sw as u16).to_le_bytes());
            s.fx[4] = match rng.below(8) {
                0 => rng.u32() as u8,
                1 => 0xFF,
                // Pile à moitié pleine.
                _ => {
                    let depth = 2 + rng.below(5);
                    (0..depth).fold(0, |v, k| v | 1 << ((top + k) & 7))
                }
            };
            for k in 0..8usize {
                let mut v = rng.f80();
                if k == 0 && fam == "x87 transcendantes" && rng.below(4) != 0 {
                    v = soft::F80::from_f64(((rng.u32() as f64 / 4294967296.0) - 0.5) * [1.0, 1.9, 8.0, 100.0][rng.below(4) as usize]);
                }
                s.fx[32 + 16 * k..40 + 16 * k].copy_from_slice(&v.m.to_le_bytes());
                s.fx[40 + 16 * k..42 + 16 * k].copy_from_slice(&v.e.to_le_bytes());
            }
            for k in 0..32 {
                let v = if style == 2 { rng.val() } else { rng.f32() };
                s.fx[160 + 4 * k..164 + 4 * k].copy_from_slice(&v.to_le_bytes());
            }
            let mut mx = 0x1F80;
            if rng.below(3) == 0 {
                mx |= rng.below(4) << 13 | rng.below(2) << 15 | rng.below(64);
            }
            if rng.below(12) == 0 {
                mx = mx & !0x1FBF | rng.below(64) << 7;
            }
            s.fx[24..28].copy_from_slice(&mx.to_le_bytes());
        } else {
            s.fx[0..2].copy_from_slice(&0x27Fu16.to_le_bytes());
            s.fx[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
        }
        if matches!(i.op, 0xA4..=0xA7 | 0xAA..=0xAF) {
            s.r[ECX] = rng.below(40);
            let near = DATA + 0x400 + rng.below(0x1800 - 0x400 - 0x200);
            s.r[ESI] = near;
            s.r[EDI] = if rng.below(2) == 0 { near.wrapping_add(rng.below(16)).wrapping_sub(8) } else { DATA + 0x400 + rng.below(0x1000) };
            return Some(s);
        }
        match i.op {
            0xD7 => {
                s.r[EBX] = DATA + rng.below(0x1E00);
                return Some(s);
            }
            0xE0..=0xE3 if rng.below(2) == 0 => s.r[ECX] = rng.below(3),
            0x1F7 => s.r[EDI] = DATA + rng.below(0x1F00),
            0xA0..=0xA3 => {
                let t = DATA + rng.below(0x1F00);
                let l = b.len();
                b[l - 4..].copy_from_slice(&t.to_le_bytes());
                i.disp = t;
                return Some(s);
            }
            0xC8 => {
                // ENTER : peu de niveaux, petite zone, EBP dans les données.
                let l = b.len();
                b[l - 3] = rng.u32() as u8;
                b[l - 2] = rng.below(2) as u8;
                b[l - 1] = b[l - 1] & 0xE0 | rng.below(5) as u8;
                return Some(s);
            }
            0x9D => {
                // POPF : ni TF, ni AC, ni NT ; IF mis.
                let o = (s.r[ESP] - DATA) as usize;
                let f = (rng.u32() & (ARITH | DF)) | 0x202;
                self.mem[o..o + 4].copy_from_slice(&f.to_le_bytes());
                return Some(s);
            }
            0x1C7 if rng.below(2) == 0 => {}
            _ => {}
        }
        if !i.has_modrm || !i.is_mem() || i.op == 0x8D {
            // ESP comme opérande : gardé lisible pour les instructions de pile.
            return Some(s);
        }
        if i.a16 {
            return None;
        }
        let len = mem_len(i);
        let mut t = DATA + 0x100 + rng.below(0x1E00 - 0x100 - len);
        if len == 512 || (i.op >= 0x100 && rng.below(8) != 0) {
            t &= !15;
        } else if rng.below(2) == 0 {
            t &= !3;
        }
        let bt = matches!(i.op, 0x1A3 | 0x1AB | 0x1B3 | 0x1BB);
        let (base, index) = (i.base as usize, i.index as usize);
        let disp_len = if i.base == 8 || (i.modrm >> 6) == 2 { 4 } else { 0 };
        if disp_len == 4 {
            let imm = b.len() - imm_len(i) - 4;
            let mut x = *i;
            x.disp = 0;
            self.cpu.r = s.r;
            let d = t.wrapping_sub(self.cpu.lea(&x));
            b[imm..imm + 4].copy_from_slice(&d.to_le_bytes());
            i.disp = d;
        } else {
            if base == index {
                return None;
            }
            self.cpu.r = s.r;
            let d = t.wrapping_sub(self.cpu.lea(i));
            s.r[base] = s.r[base].wrapping_add(d);
            if base == ESP && !(DATA + 0x400..DATA + 0x1800).contains(&s.r[ESP]) {
                return None;
            }
        }
        if bt {
            // Décalage de bit borné : l'index ne doit pas déplacer l'adresse hors des données.
            let r = i.reg();
            if r == base || r == index {
                return None;
            }
            s.r[r] = (rng.below(0x700) as i32 - 0x380) as u32 & if i.o16 { 0xFFFF } else { !0 };
        }
        if i.op == 0x62 && rng.below(3) != 0 {
            let o = (t - DATA) as usize;
            let v = s.r[i.reg()] as i32;
            self.mem[o..o + 4].copy_from_slice(&v.saturating_sub(5).to_le_bytes());
            if i.o16 {
                self.mem[o..o + 2].copy_from_slice(&(v as i16).saturating_sub(5).to_le_bytes());
                self.mem[o + 2..o + 4].copy_from_slice(&(v as i16).saturating_add(5).to_le_bytes());
            } else {
                self.mem[o + 4..o + 8].copy_from_slice(&v.saturating_add(5).to_le_bytes());
            }
        }
        if matches!(i.op, 0x1B1 | 0x1B0) && rng.below(2) == 0 {
            let o = (t - DATA) as usize;
            self.mem[o..o + 4].copy_from_slice(&s.r[EAX].to_le_bytes());
        }
        if i.op == 0x1C7 && rng.below(2) == 0 {
            let o = (t - DATA) as usize;
            self.mem[o..o + 4].copy_from_slice(&s.r[EAX].to_le_bytes());
            self.mem[o + 4..o + 8].copy_from_slice(&s.r[EDX].to_le_bytes());
        }
        if i.op == 0x1AE && i.reg() == 2 {
            let o = (t - DATA) as usize;
            let v = (0x1F80 | rng.u32() & 0xE03F) | if rng.below(8) == 0 { 0x10000 } else { 0 };
            self.mem[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        if i.op == 0x1AE && i.reg() == 1 {
            let o = (t - DATA) as usize;
            self.mem[o + 24..o + 28].copy_from_slice(&(0x1F80 | rng.u32() & 0xE03F).to_le_bytes());
            let cw = 0x37F | rng.u32() & 0xC00;
            self.mem[o..o + 2].copy_from_slice(&(cw as u16).to_le_bytes());
            self.mem[o + 2..o + 4].copy_from_slice(&((rng.u32() & 0x7F7F) as u16).to_le_bytes());
            self.mem[o + 5] = 0;
        }
        if i.op == 0xDF && i.reg() == 4 {
            let o = (t - DATA) as usize;
            for k in 0..9 {
                self.mem[o + k] = (rng.below(10) << 4 | rng.below(10)) as u8;
            }
        }
        if i.op == 0xD9 && matches!(i.reg(), 4) || i.op == 0xDD && i.reg() == 4 {
            // Environnement : exceptions masquées ou non, mot de contrôle et d'état quelconques.
            let o = (t - DATA) as usize;
            let n = if i.o16 { 2 } else { 4 };
            let cw = 0x7F | rng.u32() & 0xF00;
            self.mem[o..o + 2].copy_from_slice(&(cw as u16).to_le_bytes());
            self.mem[o + 2 * n..o + 2 * n + 2].copy_from_slice(&(rng.u32() as u16).to_le_bytes());
        }
        Some(s)
    }

    fn put_code(&mut self, b: &[u8]) {
        let mut c = b.to_vec();
        c.resize(b.len() + 16, 0x90);
        self.cpu.mem.put_bytes(Native::insn_addr(), &c);
    }
}

fn imm_len(i: &Insn) -> usize {
    match i.op {
        0x69 | 0x81 | 0xC7 => i.vsize() as usize,
        0x80 | 0x82 | 0x83 | 0x6B | 0xC0 | 0xC1 | 0xC6 | 0x170..=0x173 | 0x1A4 | 0x1AC | 0x1BA | 0x1C2 | 0x1C4..=0x1C6 => 1,
        0xF6 if i.reg() < 2 => 1,
        0xF7 if i.reg() < 2 => i.vsize() as usize,
        _ => 0,
    }
}

fn is_branch(op: u16) -> bool {
    matches!(op, 0x70..=0x7F | 0x180..=0x18F | 0xE0..=0xE3)
}

#[derive(Default)]
struct Count {
    forms: std::collections::BTreeSet<(u16, u8, bool, u8)>,
    runs: u64,
    faults: u64,
    bad: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Who {
    Interp,
    Jit,
}

fn campaign(who: Who, per_form: usize, filter: impl Fn(&Form) -> bool) {
    let mut t = Bench::new();
    let mut seed = 0x9E37_79B9_7F4A_7C15;
    if let Ok(s) = std::env::var("X86_SEED") {
        seed ^= s.parse::<u64>().unwrap().wrapping_mul(0xD134_2543_DE82_EF95);
    }
    let mut rng = Rng(seed);
    let mut fam: BTreeMap<&str, Count> = BTreeMap::new();
    let mut shown = 0;
    let mut per_op: BTreeMap<(u16, usize), u32> = BTreeMap::new();
    let only = std::env::var("X86_OP").ok().map(|s| u16::from_str_radix(&s, 16).unwrap());
    let all = forms();
    for f in all.iter().filter(|f| filter(f)) {
        if only.is_some_and(|o| o != f.op) {
            continue;
        }
        let mut done = 0;
        let mut tries = 0;
        while done < per_form && tries < per_form * 40 {
            tries += 1;
            let Some((mut b, mut i)) = encode(f, &mut rng) else { continue };
            // SHLD/SHRD de 16 bits de plus de 16 : résultat indéfini.
            if matches!(f.op, 0x1A4 | 0x1AC) && f.o16 && i.imm & 31 > 16 {
                continue;
            }
            // FXSAVE natif écrit des champs non tenus ; MXCSR à lire seulement.
            let Some(s) = t.setup(&mut b, &mut i, &mut rng, f.family) else { continue };
            if matches!(f.op, 0x1A5 | 0x1AD) && f.o16 && s.r[ECX] & 31 > 16 {
                continue;
            }
            // FSCALE qui déborde avec OE ou UE non masquées : réponse propre à chaque processeur.
            if f.op == 0xD9 && f.modrm == Some(0xFD) && s.fx[0] & 0x18 != 0x18 {
                continue;
            }
            // Domaine défini de F2XM1 (|x| ≤ 1) et FYL2XP1 (|x| < 1 − √2/2).
            if f.op == 0xD9 && matches!(i.modrm, 0xF0 | 0xF9) {
                let e = u16::from_le_bytes([s.fx[40], s.fx[41]]) & 0x7FFF;
                let m = u64::from_le_bytes(s.fx[32..40].try_into().unwrap());
                if e >= if i.modrm == 0xF0 { 0x3FFF } else { 0x3FFD } && !(i.modrm == 0xF0 && e == 0x3FFF && m == 1 << 63) && e != 0x7FFF && m >> 63 != 0 {
                    continue;
                }
            }
            // Le jeu du Pentium III : pas de préfixe F3 sur les formes entières.
            let mut code = b.clone();
            if is_branch(f.op) {
                // Cible : juste après le marqueur (10 octets).
                let l = code.len();
                if f.op >= 0x100 {
                    code[l - 4..].copy_from_slice(&10u32.to_le_bytes());
                } else {
                    code[l - 1] = 10;
                }
                b = code.clone();
                code.extend([0xC7, 0x05]);
                code.extend(native::MARK.to_le_bytes());
                code.extend(1u32.to_le_bytes());
            }
            t.nat.set_code(&code);
            let m = t.mem.clone();
            t.nat.mem().copy_from_slice(&m);
            t.data().copy_from_slice(&m);
            t.load_state(&s);
            t.put_code(&b);
            t.cpu.eip = Native::insn_addr();
            let c = fam.entry(f.family).or_default();
            c.runs += 1;
            c.forms.insert((f.op, if i.has_modrm { if i.is_mem() { i.reg() as u8 } else { i.modrm } } else { 0 }, f.o16, i.rep));
            let r = match who {
                Who::Interp => t.cpu.step(),
                Who::Jit => t.eng.run_one(&mut t.cpu),
            };
            let got = t.read_state();
            let eip = t.cpu.eip;
            if std::env::var("X86_TRACE").is_ok() {
                println!("{b:02x?} {:08x?}", s.r);
            }
            // Une interruption pendant le passage en mode 32 bits peut faire perdre DS/ES (segments nuls) :
            // l'essai natif est alors refait.
            let mut nat = t.nat.run(&s);
            for _ in 0..4 {
                if r.is_ok() && nat == Err(0xC000_0005) {
                    t.nat.mem().copy_from_slice(&m);
                    nat = t.nat.run(&s);
                }
            }
            let mut err = None;
            match (&r, &nat) {
                (Err(_), Err(_)) => {
                    c.faults += 1;
                    if !matches!(r, Err(Stop::Fault(v)) if fault_matches(v, nat.as_ref().err().copied().unwrap())) {
                        err = Some(format!("exception {r:?} / {:x}", nat.as_ref().err().unwrap()));
                    } else if f.op < 0xD8 || f.op > 0xDF {
                        // Rien ne doit avoir changé (hors MXCSR) ; la mémoire est comparée ci-dessous.
                        let keep = diff(&s, &got, ARITH | DF, if i.op == 0x9B { 0 } else { 0x3FFF }, 0xFFC0, 0);
                        if let Some(d) = keep {
                            err = Some(format!("après exception : {d}"));
                        }
                    }
                }
                (Ok(_), Err(e)) => err = Some(format!("exception native {e:x}, rien ici")),
                (Err(e), Ok(_)) => err = Some(format!("{e:?} ici, rien en natif")),
                (Ok(_), Ok(n)) => {
                    let und = undefined(&i, &s);
                    let trans = f.family == "x87 transcendantes";
                    let approx = f.op == 0x152 || f.op == 0x153;
                    // C0, C2, C3 indéfinis après les opérations qui ne les définissent pas ; C1 après les
                    // transcendantes ; PE après un résultat exact au dernier rang près.
                    let mut sw: u16 = sw_mask(&i, trans, &s, n);
                    // Voie rapide : PE, C1 et les bits d'exception de MXCSR ne sont pas tenus.
                    let relaxed = who == Who::Jit && !t.eng.force_slow;
                    if relaxed {
                        sw &= !0x0220;
                    }
                    let (mut n2, mut got2) = (n.clone(), got.clone());
                    if trans || matches!(i.op, 0xD9 if i.modrm == 0xF5 || i.modrm == 0xF8) {
                        partial_mask(&i, &mut n2, &mut got2);
                    }
                    if approx {
                        if let Some(d) = approx_diff(&mut n2, &mut got2, i.reg()) {
                            err = Some(d);
                        }
                    }
                    if i.op == 0x1D7 || i.op == 0x1C5 {}
                    if err.is_none() {
                        err = diff(&n2, &got2, (ARITH | DF) & !und, sw, if relaxed { 0xFFC0 } else { 0xFFFF }, if trans { 1 } else { 0 });
                    }
                    if err.is_none() && is_branch(f.op) {
                        let next = Native::insn_addr() + b.len() as u32;
                        let want = if t.nat.mark() != 0 { next } else { next + 10 };
                        if eip != want {
                            err = Some(format!("eip {eip:x} au lieu de {want:x}"));
                        }
                    } else if err.is_none() && eip != Native::insn_addr() + b.len() as u32 {
                        err = Some(format!("eip {eip:x}"));
                    }
                }
            }
            if err.is_none() {
                // Champs non tenus des images FPU (pointeurs), réservés.
                let mut nm = t.nat.mem().to_vec();
                mask_mem(&i, &s, &t.cpu, &mut nm, t.cpu.mem.ram[(DATA - BASE) as usize..][..DATA_LEN].as_ref());
                let gm = &t.cpu.mem.ram[(DATA - BASE) as usize..][..DATA_LEN];
                // Sous ESP, le système a rangé le contexte de l'exception.
                let from = if nat.is_err() { (s.r[ESP] - DATA) as usize & !3 } else { 0 };
                if let Some(k) = (from..DATA_LEN).find(|&k| nm[k] != gm[k]) {
                    err = Some(format!("mémoire {:x} : {:02x?} au lieu de {:02x?}", k, &gm[k..(k + 12).min(DATA_LEN)], &nm[k..(k + 12).min(DATA_LEN)]));
                }
            }
            if let Some(e) = err {
                c.bad += 1;
                let n = per_op.entry((f.op, i.reg())).or_insert(0);
                *n += 1;
                if shown < 60 && *n < 3 {
                    shown += 1;
                    let w = |o: usize| u16::from_le_bytes([s.fx[o], s.fx[o + 1]]);
                    println!("[{}] {:02x?} op {:x}/{} : {e}\n    r {:08x?} fl {:x} cw {:04x} sw {:04x} tw {:02x} mx {:02x?} st {}", f.family, b, i.op, i.reg(), s.r, s.flags, w(0), w(2), s.fx[4], &s.fx[24..26], (0..8).map(|k| format!("{:04x}:{:016x} ", w(40 + 16 * k), u64::from_le_bytes(s.fx[32 + 16 * k..40 + 16 * k].try_into().unwrap()))).collect::<String>());
                }
            }
            done += 1;
        }
        if done == 0 && f.modrm.is_none() {
            // Forme qui n'existe pas (ModRM imposé invalide) : rien à essayer.
        }
    }
    let (mut bad, mut runs, mut nforms) = (0, 0, 0);
    for (k, c) in &fam {
        println!("{k} : {} formes, {} exécutions comparées ({} exceptions), {} différences", c.forms.len(), c.runs, c.faults, c.bad);
        bad += c.bad;
        runs += c.runs;
        nforms += c.forms.len();
    }
    println!("total : {nforms} formes, {runs} exécutions comparées, {bad} différences");
    assert_eq!(bad, 0);
}

fn fault_matches(v: u32, n: u32) -> bool {
    match v {
        EXC_DE => n == 0xC000_0094 || n == 0xC000_0095,
        EXC_BR => n == 0xC000_008C,
        EXC_GP => n == 0xC000_0005,
        EXC_PF => n == 0xC000_0005,
        EXC_XM => matches!(n, 0xC000_02B4 | 0xC000_02B5 | 0xC000_008D..=0xC000_0093),
        EXC_MF => matches!(n, 0xC000_008D..=0xC000_0093),
        EXC_UD => n == 0xC000_001D,
        _ => false,
    }
}

fn sw_mask(i: &Insn, trans: bool, _s: &State, _n: &State) -> u16 {
    let mut m = 0xFFFF;
    if trans {
        m &= !0x0220;
    }
    // FSCALE qui déborde même avec l'exposant corrigé (exceptions non masquées) : C1 non tenu.
    if i.op == 0xD9 && i.modrm == 0xFD && _s.fx[0] & 0x18 != 0x18 {
        m &= !0x200;
    }
    m
}

/// FPREM partiel (nombre de bits libre) et transcendantes : ce qui n'est pas défini n'est pas comparé.
fn partial_mask(_i: &Insn, n: &mut State, g: &mut State) {
    let w = |s: &State, o: usize| u16::from_le_bytes([s.fx[o], s.fx[o + 1]]);
    if matches!(_i.modrm, 0xF5 | 0xF8) && w(n, 2) & 0x400 != 0 && w(g, 2) & 0x400 != 0 {
        for s in [n, g] {
            for k in 32..42 {
                s.fx[k] = 0;
            }
            // Pas de comparaison de l'exposant : réduction d'un nombre de bits propre au processeur.
        }
    }
}

/// Approximations : erreur relative ≤ 1,5 × 2^-12.
fn approx_diff(n: &mut State, g: &mut State, reg: usize) -> Option<String> {
    for j in 0..4 {
        let o = 160 + 16 * reg + 4 * j;
        let a = u32::from_le_bytes(n.fx[o..o + 4].try_into().unwrap());
        let b = u32::from_le_bytes(g.fx[o..o + 4].try_into().unwrap());
        let (x, y) = (f32::from_bits(a), f32::from_bits(b));
        if a != b && !(x.is_finite() && y.is_finite() && ((x - y) / x).abs() < 1.5 / 4096.0 * 2.0) && !(x.abs() < 1.2e-38 && y.abs() < 1.2e-38) {
            return Some(format!("approximation {b:08x} / {a:08x}"));
        }
        g.fx[o..o + 4].copy_from_slice(&a.to_le_bytes());
    }
    None
}

fn mask_mem(i: &Insn, s: &State, cpu: &Cpu, nat: &mut [u8], got: &[u8]) {
    let _ = cpu;
    if !i.has_modrm || !i.is_mem() {
        return;
    }
    let mut a = i.disp;
    if i.base < 8 {
        a = a.wrapping_add(s.r[i.base as usize]);
    }
    if i.index < 8 {
        a = a.wrapping_add(s.r[i.index as usize] << i.scale);
    }
    let o = a.wrapping_sub(DATA) as usize;
    if o >= DATA_LEN {
        return;
    }
    let mut skip = |r: std::ops::Range<usize>| {
        for k in r {
            if o + k < DATA_LEN {
                nat[o + k] = got[o + k];
            }
        }
    };
    match i.op {
        0x1AE if i.reg() == 0 => {
            skip(6..24);
            skip(28..32);
            skip(288..512);
            for k in 0..8 {
                skip(42 + 16 * k..48 + 16 * k);
            }
        }
        0xD9 | 0xDD if i.reg() == 6 => {
            if i.o16 {
                skip(6..14);
            } else {
                skip(12..28);
            }
        }
        _ => {}
    }
}

fn n_per_form() -> usize {
    std::env::var("X86_N").ok().and_then(|s| s.parse().ok()).unwrap_or(300)
}

fn is_int(f: &Form) -> bool {
    !f.family.starts_with("x87") && f.family != "MMX" && !f.family.starts_with("SSE") && !f.family.starts_with("FX")
}

#[test]
fn interp_int_vs_native() {
    campaign(Who::Interp, n_per_form(), is_int);
}
#[test]
fn interp_fpu_vs_native() {
    campaign(Who::Interp, n_per_form(), |f| f.family.starts_with("x87"));
}
#[test]
fn interp_simd_vs_native() {
    campaign(Who::Interp, n_per_form(), |f| !is_int(f) && !f.family.starts_with("x87"));
}
/// Variante lente : x87 et SSE par les routines exactes, tous les drapeaux comparés.
#[test]
fn jit_slow_vs_native() {
    std::env::set_var("X86_FORCE_SLOW", "1");
    let r = std::panic::catch_unwind(|| campaign(Who::Jit, n_per_form() / 8, |f| !is_int(f)));
    std::env::remove_var("X86_FORCE_SLOW");
    r.unwrap();
}
#[test]
fn jit_int_vs_native() {
    campaign(Who::Jit, n_per_form() / 4, is_int);
}
#[test]
fn jit_fpu_vs_native() {
    campaign(Who::Jit, n_per_form() / 4, |f| f.family.starts_with("x87"));
}
#[test]
fn jit_simd_vs_native() {
    campaign(Who::Jit, n_per_form() / 4, |f| !is_int(f) && !f.family.starts_with("x87"));
}

#[test]
fn native_smoke() {
    let mut t = Bench::new();
    let mut s = State { r: [DATA + 64, 2, 3, 4, DATA + 0x1000, 6, 7, 8], flags: 0x202, fx: vec![0; 512] };
    s.fx[0] = 0x7F;
    s.fx[1] = 3;
    s.fx[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
    for code in [&[0x90u8][..], &[0x40], &[0x37], &[0x60, 0x61], &[0x8B, 0x10], &[0xF7, 0xF1], &[0x31, 0xC9, 0xF7, 0xF1], &[0xA1, 0, 0, 0, 0], &[0x0F, 0x0B]] {
        t.nat.set_code(code);
        println!("{code:02x?}");
        let r = t.nat.run(&s);
        println!("{:x?}", r.map(|s| (s.r, s.flags)));
    }
}
