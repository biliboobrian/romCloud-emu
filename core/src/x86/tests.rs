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
    let probe = |b: &Vec<u8>| decode(0, &mut |a| Ok(b.get(a as usize).copied().unwrap_or(0))).unwrap();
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
    /// Variante lente (x87 et SSE par les routines exactes).
    JitSlow,
}

fn campaign(who: Who, per_form: usize, filter: impl Fn(&Form) -> bool) {
    let mut t = Bench::new();
    t.eng.force_slow = who == Who::JitSlow;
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
                _ => t.eng.run_one(&mut t.cpu),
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
                if nat == Err(0xC000_0005) && !matches!(r, Err(Stop::Fault(v)) if fault_matches(v, 0xC000_0005)) {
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
                    let relaxed = who == Who::Jit;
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
    campaign(Who::JitSlow, n_per_form() / 8, |f| !is_int(f));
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

// ---------------------------------------------------------------------------------------------------
// Suites d'instructions (blocs, sauts, boucles) : code traduit contre le processeur du PC.

/// Instruction au hasard, opérande mémoire absolu dans les données ; None : à retirer.
fn seq_insn(kind: u32, depth: &mut i32, rng: &mut Rng) -> Option<Vec<u8>> {
    let mem = |rng: &mut Rng, reg: u8, align: u32| -> Vec<u8> {
        let a = DATA + 0x100 + rng.below(0x100) / align * align;
        let mut v = vec![5 | reg << 3];
        v.extend(a.to_le_bytes());
        v
    };
    // Registres autres qu'ESP.
    let r = |rng: &mut Rng| [0u8, 1, 2, 3, 5, 6, 7][rng.below(7) as usize];
    let mut b = Vec::new();
    match kind {
        0 => {
            let o16 = rng.below(5) == 0;
            if o16 {
                b.push(0x66);
            }
            let byte = rng.below(4) == 0 && !o16;
            match rng.below(17) {
                0..=4 => {
                    let op = (rng.below(8) as u8) << 3 | if rng.below(2) == 0 { 0 } else { 2 } | !byte as u8;
                    b.push(op);
                    if rng.below(2) == 0 {
                        let g = if byte { rng.below(8) as u8 } else { r(rng) };
                        b.extend(mem(rng, g, 1));
                    } else {
                        let (x, y) = if byte { (rng.below(8) as u8, rng.below(8) as u8) } else { (r(rng), r(rng)) };
                        b.push(0xC0 | x << 3 | y);
                    }
                }
                5 => {
                    b.push(0x83);
                    b.push(0xC0 | (rng.below(8) as u8) << 3 | r(rng));
                    b.push(rng.u32() as u8);
                }
                6 => b.push(0x40 | (rng.below(2) as u8) << 3 | r(rng)),
                7 => {
                    b.push(0xF7);
                    b.push(0xC0 | (2 + rng.below(2) as u8) << 3 | r(rng));
                }
                8 => {
                    // Décalage ou rotation d'un bit.
                    b.push(0xD1);
                    b.push(0xC0 | (rng.below(8) as u8) << 3 | r(rng));
                    b.extend([0x85, 0xC0 | r(rng) * 9]);
                }
                9 => {
                    b.push(if rng.below(2) == 0 { 0xC1 } else { 0xD3 });
                    b.push(0xC0 | (rng.below(8) as u8) << 3 | r(rng));
                    if *b.iter().rev().nth(1).unwrap() == 0xC1 {
                        b.push(rng.u32() as u8);
                    }
                    b.extend([0x85, 0xC0 | r(rng) * 9]);
                }
                10 => {
                    b.extend([0x0F, 0x40 | rng.below(16) as u8, 0xC0 | r(rng) << 3 | r(rng)]);
                }
                11 => {
                    b.extend([0x0F, 0x90 | rng.below(16) as u8, 0xC0 | rng.below(8) as u8]);
                    if o16 {
                        b.remove(0);
                    }
                }
                12 => {
                    b.extend([0x0F, [0xB6, 0xBE, 0xB7, 0xBF][rng.below(4) as usize]]);
                    let g = r(rng);
                    b.extend(mem(rng, g, 1));
                }
                13 => {
                    b.push(if rng.below(2) == 0 { 0x8B } else { 0x89 });
                    let g = r(rng);
                    b.extend(mem(rng, g, 1));
                }
                14 => {
                    let x = r(rng);
                    if rng.below(2) == 0 {
                        b = vec![0x50 | x];
                    } else {
                        b = vec![0x58 | x];
                    }
                }
                15 => {
                    b = vec![0x0F, 0xAF, 0xC0 | r(rng) << 3 | r(rng), 0x39, 0xC0 | r(rng) << 3 | r(rng)];
                }
                _ => {
                    b = match rng.below(5) {
                        0 => vec![0x0F, 0xC8 | r(rng)],
                        1 => vec![0x98],
                        2 => vec![0x99],
                        3 => vec![0xF5 + [0u8, 3, 4][rng.below(3) as usize]],
                        _ => vec![0x8D, 0x44 | r(rng) << 3, [0x8B, 0x41, 0x5E, 0xD7][rng.below(4) as usize], rng.u32() as u8],
                    };
                }
            }
        }
        1 => {
            // x87 : profondeur de pile tenue entre 0 et 6.
            let d = *depth;
            match rng.below(14) {
                0..=3 if d < 6 => {
                    let (op, reg) = [(0xD9u8, 0u8), (0xDD, 0), (0xDB, 0), (0xDF, 0), (0xD9, 0)][rng.below(5) as usize];
                    b.push(op);
                    let m = mem(rng, reg, 8);
                    b.extend(m);
                    *depth += 1;
                }
                4 if d < 6 => {
                    b = vec![0xD9, [0xE8, 0xEE][rng.below(2) as usize]];
                    *depth += 1;
                }
                5 if d >= 1 && d < 6 => {
                    b = vec![0xD9, 0xC0 | rng.below(d as u32) as u8];
                    *depth += 1;
                }
                6 | 7 if d >= 1 => {
                    let op = [0xD8u8, 0xDC, 0xDA, 0xDE][rng.below(4) as usize];
                    b.push(op);
                    let k = [0u8, 1, 4, 5, 6, 7, 2][rng.below(7) as usize];
                    let m = mem(rng, k, 8);
                    b.extend(m);
                }
                8 | 9 if d >= 2 => {
                    let k = [0u8, 1, 4, 5, 6, 7][rng.below(6) as usize];
                    let op = [0xD8u8, 0xDC, 0xDE][rng.below(3) as usize];
                    b = vec![op, 0xC0 | k << 3 | (1 + rng.below(d as u32 - 1) as u8)];
                    if op == 0xDE {
                        *depth -= 1;
                    }
                }
                10 if d >= 2 => b = vec![0xD9, 0xC8 | rng.below(d as u32) as u8],
                11 if d >= 1 => {
                    let (op, reg) = [(0xD9u8, 2u8), (0xD9, 3), (0xDD, 2), (0xDD, 3), (0xDB, 3), (0xDF, 3), (0xDF, 7)][rng.below(7) as usize];
                    b.push(op);
                    let m = mem(rng, reg, 8);
                    b.extend(m);
                    if reg & 1 != 0 {
                        *depth -= 1;
                    }
                }
                12 if d >= 2 => {
                    b = match rng.below(3) {
                        0 => vec![0xD8, 0xD1, 0xDF, 0xE0, 0x25, 0xDF, 0xFD, 0xFF, 0xFF],
                        1 => vec![0xDB, 0xF1],
                        _ => vec![0xDD, 0xE1, 0xDF, 0xE0, 0x25, 0xDF, 0xFD, 0xFF, 0xFF],
                    }
                }
                13 if d >= 1 => b = vec![0xD9, [0xE0, 0xE1, 0xFA, 0xFC, 0xFE, 0xE4][rng.below(6) as usize]],
                _ => return None,
            }
        }
        2 => {
            let scalar = rng.below(2) == 0;
            if scalar {
                b.push(0xF3);
            }
            let op = [0x58u8, 0x59, 0x5C, 0x5D, 0x5E, 0x5F, 0x51, 0x10, 0x11, 0xC2][rng.below(10) as usize];
            b.extend([0x0F, op]);
            let x = rng.below(8) as u8;
            if rng.below(2) == 0 {
                b.push(0xC0 | x << 3 | rng.below(8) as u8);
            } else {
                b.extend(mem(rng, x, 16));
            }
            if op == 0xC2 {
                b.push(rng.below(8) as u8);
            }
            if rng.below(4) == 0 {
                b = match rng.below(5) {
                    0 => vec![0x0F, 0xC6, 0xC0 | x << 3 | rng.below(8) as u8, rng.u32() as u8],
                    1 => vec![0x0F, 0x54 + rng.below(4) as u8, 0xC0 | x << 3 | rng.below(8) as u8],
                    2 => vec![0x0F, 0x2E, 0xC0 | x << 3 | rng.below(8) as u8],
                    3 => vec![0x0F, 0x14 + rng.below(2) as u8, 0xC0 | x << 3 | rng.below(8) as u8],
                    _ => vec![0xF3, 0x0F, 0x2C + rng.below(2) as u8, 0xC0 | r(rng) << 3 | rng.below(8) as u8],
                };
            }
        }
        _ => {
            let op = (0xD1 + rng.below(0x2E)) as u8;
            let op = if rng.below(3) == 0 { 0x60 + rng.below(12) as u8 } else { op };
            if matches!(op, 0xD4 | 0xD6 | 0xD7 | 0xE6 | 0xE7 | 0xF0 | 0xF4 | 0xF7 | 0xFB | 0xFF) {
                return None;
            }
            b.extend([0x0F, op]);
            let x = rng.below(8) as u8;
            if rng.below(3) != 0 {
                b.push(0xC0 | x << 3 | rng.below(8) as u8);
            } else {
                b.extend(mem(rng, x, 8));
            }
        }
    }
    Some(b)
}

fn sequences(kinds: &[u32], count: usize) {
    let mut t = Bench::new();
    let mut rng = Rng(0xA076_1D64_78BD_642F ^ std::env::var("X86_SEED").ok().map_or(0, |s| s.parse::<u64>().unwrap().wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    let (mut bad, mut insns, mut runs) = (0, 0u64, 0u64);
    for n in 0..count {
        let kind = kinds[n % kinds.len()];
        let mut body: Vec<Vec<u8>> = Vec::new();
        let mut depth = 0;
        let len = 2 + rng.below(20);
        for _ in 0..len {
            let k = if kind == 9 { rng.below(3) } else { kind };
            if let Some(b) = seq_insn(k, &mut depth, &mut rng) {
                body.push(b);
            }
        }
        // Sauts vers l'avant au-dessus d'instructions entières (sans pile x87 : la profondeur changerait).
        let mut code: Vec<u8> = Vec::new();
        let jumps = kind == 0 || kind == 2;
        let mut k = 0;
        while k < body.len() {
            if jumps && rng.below(5) == 0 && k + 1 < body.len() {
                let skip = (1 + rng.below(3) as usize).min(body.len() - k - 1);
                let dist: usize = body[k..k + skip].iter().map(|b| b.len()).sum();
                // La destination laisse aux blocs la possibilité de se rejoindre.
                let nested = body[k..k + skip].concat();
                code.extend([0x70 | rng.below(16) as u8, dist as u8]);
                code.extend(nested);
                k += skip;
                continue;
            }
            code.extend(&body[k]);
            k += 1;
        }
        // Boucle : compteur en mémoire hors de portée des opérandes.
        let cnt = DATA + 0x1FF0;
        let looped = jumps && rng.below(2) == 0 && code.len() < 100;
        if looped {
            let mut c = code.clone();
            c.extend([0xFF, 0x0D]);
            c.extend(cnt.to_le_bytes());
            let d = -(c.len() as i32) - 2;
            if d < -128 {
                continue;
            }
            c.extend([0x75, d as u8]);
            code = c;
        }
        if code.len() > 230 {
            continue;
        }
        insns += body.len() as u64;
        for trial in 0..12 {
            let mut s = State { r: [0; 8], flags: 0x202 | rng.u32() & ARITH, fx: vec![0; 512] };
            for r in s.r.iter_mut() {
                *r = rng.val();
            }
            s.r[ESP] = DATA + 0x1000;
            let ctl = [2u32, 2, 0, 3, 0xE, 6][rng.below(6) as usize];
            let cw = 0x7F | ctl << 8;
            s.fx[0..2].copy_from_slice(&(cw as u16).to_le_bytes());
            let top = rng.below(8) << 11;
            s.fx[2..4].copy_from_slice(&(top as u16).to_le_bytes());
            s.fx[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
            for k in 0..32 {
                let v = rng.f32();
                s.fx[160 + 4 * k..164 + 4 * k].copy_from_slice(&v.to_le_bytes());
            }
            if kind == 3 {
                s.fx[4] = 0xFF;
                s.fx[2] = 0;
                s.fx[3] = 0;
                for k in 0..8 {
                    let v = rng.next();
                    s.fx[32 + 16 * k..40 + 16 * k].copy_from_slice(&v.to_le_bytes());
                    s.fx[40 + 16 * k] = 0xFF;
                    s.fx[41 + 16 * k] = 0xFF;
                }
            }
            let plain = trial % 3 != 0;
            for k in (0..DATA_LEN).step_by(8) {
                let v = match rng.below(3) {
                    0 if plain => ((rng.below(4000) as f64 - 2000.0) * 0.25).to_bits(),
                    1 if plain => (((rng.below(4000) as f32 - 2000.0) * 0.25).to_bits() as u64) << 32 | ((rng.below(400) as f32) * 0.5).to_bits() as u64,
                    0 => rng.f64(),
                    1 => rng.f32() as u64 | (rng.f32() as u64) << 32,
                    _ => rng.val() as u64 | (rng.val() as u64) << 32,
                };
                t.mem[k..k + 8].copy_from_slice(&v.to_le_bytes());
            }
            let m = {
                t.mem[0x1FF0..0x1FF4].copy_from_slice(&(1 + rng.below(6)).to_le_bytes());
                t.mem.clone()
            };
            t.data().copy_from_slice(&m);
            t.load_state(&s);
            if trial == 0 {
                t.put_code(&code);
                t.nat.set_code(&code);
            }
            t.cpu.eip = Native::insn_addr();
            let end = Native::insn_addr() + code.len() as u32;
            t.eng.hle = end..end + 1;
            t.cpu.budget = 100_000;
            let ev = t.eng.run(&mut t.cpu);
            let got = t.read_state();
            let mut nat;
            let mut tries = 0;
            loop {
                t.nat.mem().copy_from_slice(&m);
                nat = t.nat.run(&s);
                tries += 1;
                if nat != Err(0xC000_0005) || tries > 4 {
                    break;
                }
            }
            runs += 1;
            let mut err = None;
            match nat {
                Ok(nn) => {
                    if ev != super::engine::Event::Hle(end) {
                        err = Some(format!("sortie {ev:x?}"));
                    }
                    let trans = code.windows(2).any(|w| w == [0xD9, 0xFE]);
                    let mut nn = nn;
                    // Registres vides : contenu libre.
                    if err.is_none() {
                        err = diff(&nn, &got, (ARITH & !AF) | DF, !0x0220, 0xFFC0, if trans { 4 } else { 0 });
                    }
                    if err.is_none() && !trans {
                        let g = &t.cpu.mem.ram[(DATA - BASE) as usize..][..DATA_LEN];
                        if let Some(k) = (0..DATA_LEN).find(|&k| t.nat.mem()[k] != g[k]) {
                            err = Some(format!("mémoire {k:x}"));
                        }
                    }
                    nn.flags = 0;
                }
                Err(e) => err = Some(format!("exception native {e:x}")),
            }
            if let Some(e) = err {
                bad += 1;
                if bad <= 12 {
                    println!("suite {n} essai {trial} genre {kind} : {e}\n   {:02x?} cw {cw:x}\n   r {:08x?}", code, s.r);
                }
                break;
            }
        }
    }
    println!("suites : {insns} instructions, {runs} exécutions comparées, {bad} différences, {} sorties lentes", t.eng.slow_exits);
    assert_eq!(bad, 0);
}

fn n_seq() -> usize {
    std::env::var("X86_SEQ").ok().and_then(|s| s.parse().ok()).unwrap_or(600)
}
#[test]
fn seq_int_vs_native() {
    sequences(&[0], n_seq());
}
#[test]
fn seq_x87_vs_native() {
    sequences(&[1], n_seq());
}
#[test]
fn seq_sse_mmx_vs_native() {
    sequences(&[2, 3], n_seq());
}
#[test]
fn seq_mixed_vs_native() {
    sequences(&[9], n_seq());
}

/// Programmes réels compilés pour le 32 bits (X86_PE : dossier de « nom.pe » et, à côté, « nom.exe » que
/// Windows exécute) : même empreinte attendue, et vitesses comparées.
#[test]
fn real_programs() {
    let Ok(dir) = std::env::var("X86_PE") else { return };
    let scale: u32 = std::env::var("X86_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let verify = std::env::var_os("X86_VERIFY").is_some();
    let mut list: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "pe")).collect();
    list.sort();
    for p in list {
        let d = std::fs::read(&p).unwrap();
        let g32 = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        let g16 = |o: usize| u16::from_le_bytes(d[o..o + 2].try_into().unwrap()) as usize;
        let mut cpu = Cpu::new(16 << 20);
        cpu.mem.map(0x10000, 0x10000, 0xFE0, true);
        let pe = g32(0x3C) as usize;
        let base = g32(pe + 24 + 28);
        let entry = base + g32(pe + 24 + 16);
        let first = pe + 24 + g16(pe + 20);
        for k in 0..g16(pe + 6) {
            let s = first + 40 * k;
            let (va, raw, size) = (g32(s + 12), g32(s + 20) as usize, g32(s + 16) as usize);
            cpu.mem.put_bytes(base + va, &d[raw..raw + size]);
        }
        let mut eng = super::engine::Engine::new(&mut cpu, None, 0).unwrap();
        eng.set_verify(&mut cpu, verify);
        eng.hle = 0xFEED_0000..0xFEED_0004;
        cpu.r[ESP] = 0xF0_0000;
        cpu.mem.w32(0xF0_0000, 0xFEED_0000);
        cpu.mem.w32(0xF0_0004, scale);
        cpu.eip = entry;
        let t = std::time::Instant::now();
        let mut total: u64 = 0;
        let ev = loop {
            cpu.budget = 10_000_000;
            let ev = eng.run(&mut cpu);
            total += (10_000_000 - cpu.budget) as u64;
            if ev != super::engine::Event::Budget {
                break ev;
            }
        };
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let out = std::process::Command::new(p.with_extension("exe")).arg(scale.to_string()).output().unwrap();
        let o = String::from_utf8_lossy(&out.stdout).to_string();
        let want = u32::from_str_radix(o.split_whitespace().next().unwrap(), 16).unwrap();
        let nat: f64 = o.split_whitespace().nth(1).unwrap().parse().unwrap();
        println!("{} : {ev:x?} {:08x} (natif {want:08x}), {total} instructions en {ms:.0} ms ({:.0} MIPS) ; natif {nat} ms ; rapport {:.1} ; {}", p.file_name().unwrap().to_string_lossy(), cpu.r[EAX], total as f64 / ms / 1000.0, ms / nat, eng.stats());
        if verify {
            println!("   {} régions vérifiées, {} différences", eng.verified, eng.mismatches);
            for l in eng.report.iter().take(6) {
                println!("   {l}");
            }
            assert_eq!(eng.mismatches, 0);
        }
        assert_eq!(cpu.r[EAX], want);
    }
}

/// Octets au hasard (toutes les formes décodables, préfixes compris : adresses de 16 bits, FS/GS, système,
/// transferts lointains, ports) : code traduit contre interpréteur, fautes comprises.
#[test]
fn fuzz_jit_vs_interp() {
    const LEN: usize = 0x20000;
    let mut a = Cpu::new(LEN);
    let mut b = Cpu::new(LEN);
    for c in [&mut a, &mut b] {
        c.mem.map(0, 0, LEN / 4096, true);
        c.mem.protect(0x1F000, 1, false);
        c.seg_base[FS] = 0x4000;
        c.seg_base[GS] = 0x100;
    }
    let mut eng = super::engine::Engine::new(&mut a, None, 0).unwrap();
    let mut rng = Rng(0x1234_5678_9ABC_DEF1 ^ std::env::var("X86_SEED").ok().map_or(0, |s| s.parse::<u64>().unwrap().wrapping_mul(0x9E37_79B9)));
    let n: usize = std::env::var("X86_FUZZ").ok().and_then(|s| s.parse().ok()).unwrap_or(6000);
    let (mut bad, mut faults, mut ops) = (0, 0, std::collections::BTreeSet::new());
    let mut seed_mem = vec![0u8; LEN];
    for k in (0..LEN).step_by(4) {
        seed_mem[k..k + 4].copy_from_slice(&rng.val().to_le_bytes());
    }
    for it in 0..n {
        let mut code: Vec<u8> = (0..16).map(|_| rng.u32() as u8).collect();
        // Préfixes et carte 0F plus souvent qu'au hasard.
        let mut at = 0;
        while rng.below(3) == 0 && at < 2 {
            code[at] = [0x66, 0x67, 0x64, 0x65, 0xF2, 0xF3, 0x26, 0x66][rng.below(8) as usize];
            at += 1;
        }
        if rng.below(3) == 0 {
            code[at] = 0x0F;
        }
        let i = decode(0, &mut |x| Ok(code[x as usize & 15])).unwrap();
        // RDTSC et TF/AC par POPF ou IRET : états propres au compteur ou au pas à pas.
        if i.op == 0x131 {
            continue;
        }
        ops.insert((i.op, if i.has_modrm { i.reg() as u8 } else { 0 }));
        let mut regs = [0u32; 8];
        for r in regs.iter_mut() {
            *r = match rng.below(3) {
                0 => rng.val(),
                _ => 0x8000 + rng.below(0x10000),
            };
        }
        regs[ESP] = 0x9000 + rng.below(0x2000) * 4;
        regs[ECX] = if rng.below(2) == 0 { rng.below(64) } else { regs[ECX] };
        let fl = 0x202 | rng.u32() & (ARITH | DF);
        let (top, valid, cw, mx) = (rng.below(8), rng.u32() & 0xFF, 0x7F | [2u32, 0, 3, 0xE][rng.below(4) as usize] << 8, 0x1F80 | if rng.below(4) == 0 { rng.below(4) << 13 } else { 0 });
        let fp: Vec<soft::F80> = (0..8).map(|_| rng.f80()).collect();
        let xs: Vec<u32> = (0..32).map(|_| rng.f32()).collect();
        let eip = 0x1000 + rng.below(0xF00);
        for c in [&mut a, &mut b] {
            c.mem.ram.copy_from_slice(&seed_mem);
            c.mem.put_bytes(eip, &code);
            c.r = regs;
            c.set_flags(fl);
            c.eip = eip;
            (c.ftop, c.fvalid, c.fcw, c.fsw, c.mxcsr, c.fdbl) = (top, valid, cw, 0, mx, 0);
            for k in 0..8 {
                c.fm[k] = fp[k].m;
                c.fe[k] = fp[k].e;
                for j in 0..4 {
                    c.xmm[k][j] = xs[4 * k + j];
                }
            }
            c.seg = [0x10, 8, 0x10, 0x10, 0x20, 0, 0, 0];
            c.cr = [0x8001_0031, 0, 0, 0, 0x600];
            c.budget = 1000;
            c.budget0 = 1000;
        }
        b.mem.dirty.clear();
        b.mem.smc_ok = true;
        let ra = eng.run_one(&mut a);
        let rb = b.step();
        let mut err = None;
        if ra != rb {
            err = Some(format!("{ra:?} / {rb:?}"));
        } else if ra.is_err() {
            faults += 1;
            if a.fault_addr != b.fault_addr && ra == Err(Stop::Fault(EXC_PF)) {
                err = Some(format!("adresse fautive {:x} / {:x}", a.fault_addr, b.fault_addr));
            }
        }
        a.f_materialize();
        let slow = cw & 0x3F != 0x3F;
        if err.is_none() {
            if a.r != b.r {
                err = Some(format!("registres {:08x?} / {:08x?}", a.r, b.r));
            } else if a.eip != b.eip {
                err = Some(format!("eip {:x} / {:x}", a.eip, b.eip));
            } else if a.flags() != b.flags() {
                err = Some(format!("drapeaux {:x} / {:x}", a.flags(), b.flags()));
            } else if a.seg != b.seg || a.cr != b.cr {
                err = Some("segments ou CRx".into());
            } else if a.ftop != b.ftop || a.fvalid != b.fvalid || a.fcw != b.fcw || (a.fsw ^ b.fsw) & !(if slow { 0 } else { 0x220 }) != 0 {
                err = Some(format!("x87 {} {:x} {:x} {:x} / {} {:x} {:x} {:x}", a.ftop, a.fvalid, a.fcw, a.fsw, b.ftop, b.fvalid, b.fcw, b.fsw));
            } else if (a.mxcsr ^ b.mxcsr) & !0x3F != 0 || a.xmm != b.xmm {
                err = Some(format!("SSE {:08x?} / {:08x?}", a.xmm, b.xmm));
            } else if (0..8).any(|p| a.fvalid >> p & 1 != 0 && (a.fm[p] != b.fm[p] || a.fe[p] != b.fe[p])) {
                err = Some(format!("pile x87 {:x?} / {:x?}", a.fm, b.fm));
            } else if a.mem.ram != b.mem.ram && i.op != 0x1AE && !matches!((i.op, i.reg()), (0xD9 | 0xDD, 6)) {
                err = Some("mémoire".into());
            }
        }
        if let Some(e) = err {
            bad += 1;
            if bad <= 12 {
                println!("{it} {:02x?} op {:x}/{} : {e}\n   r {regs:08x?} cw {cw:x}", &code[..i.len as usize], i.op, i.reg());
            }
        }
    }
    println!("octets au hasard : {n} instructions, {} opérations distinctes, {faults} fautes identiques, {bad} différences", ops.len());
    assert_eq!(bad, 0);
}

/// Code qui se réécrit : dans la même région, dans une autre, par la routine du système.
#[test]
fn self_modifying() {
    let mut c = Cpu::new(0x20000);
    c.mem.map(0x1000, 0x1000, 0x1F, true);
    let mut eng = super::engine::Engine::new(&mut c, None, 0).unwrap();
    // mov eax,0 ; mov ecx,10 ; L: mov byte [imm+1], cl ; imm: mov edx, 0 (octet réécrit) ; add eax, edx ;
    // dec ecx ; jnz L ; hlt
    let code: Vec<u8> = vec![0xB8, 0, 0, 0, 0, 0xB9, 10, 0, 0, 0, 0x88, 0x0D, 0x11, 0x20, 0, 0, 0xBA, 0, 0, 0, 0, 0x01, 0xD0, 0x49, 0x75, 0xF0, 0xF4];
    c.mem.put_bytes(0x2000, &code);
    c.eip = 0x2000;
    c.r[ESP] = 0x9000;
    c.budget = 10_000;
    let ev = eng.run(&mut c);
    assert_eq!(ev, super::engine::Event::Fault(EXC_INT | 0x1F4));
    assert_eq!(c.r[EAX], 55);
    // Réécriture depuis le système, puis nouvelle exécution.
    c.mem.w8(0x2006, 4);
    c.eip = 0x2000;
    c.budget = 10_000;
    eng.run(&mut c);
    assert_eq!(c.r[EAX], 10);
    println!("{}", eng.stats());
    // Une autre région appelée, dont le code change entre deux appels : mov eax, imm ; ret.
    c.mem.put_bytes(0x3000, &[0xB8, 1, 0, 0, 0, 0xC3]);
    // mov ebx,0 ; mov esi,20 ; L: call 3000 ; add ebx,eax ; inc dword [3001] ; dec esi ; jnz L ; hlt
    let mut p = vec![0xBB, 0, 0, 0, 0, 0xBE, 20, 0, 0, 0];
    let call_at = 0x4000 + p.len() as u32;
    p.push(0xE8);
    p.extend(0x3000u32.wrapping_sub(call_at + 5).to_le_bytes());
    p.extend([0x01, 0xC3, 0xFF, 0x05, 0x01, 0x30, 0, 0, 0x4E, 0x75, 0xF0, 0xF4]);
    c.mem.put_bytes(0x4000, &p);
    c.eip = 0x4000;
    c.budget = 10_000;
    eng.run(&mut c);
    assert_eq!(c.r[EBX], (1..=20).sum::<u32>());
}

/// Toutes les formes traduites pour l'ARM64 (compilées, pas exécutées) : aucune opération non gérée, aucune
/// relocalisation.
#[test]
fn compiles_for_arm64() {
    use cranelift_codegen::settings::{self, Configurable};
    let mut flags = settings::builder();
    flags.set("opt_level", "none").unwrap();
    flags.set("enable_probestack", "false").unwrap();
    flags.set("preserve_frame_pointers", "true").unwrap();
    let isa = cranelift_codegen::isa::lookup_by_name("aarch64-linux-android").unwrap().finish(settings::Flags::new(flags)).unwrap();
    let mut t = Bench::new();
    let mut rng = Rng(0xBF58_476D_1CE4_E5B9);
    let (mut n, mut bad) = (0, 0);
    let code_of = |t: &mut Bench, b: &[u8], mode: super::recomp::Mode, what: String, n: &mut u32, bad: &mut u32| {
        t.put_code(b);
        let cpu = &mut t.cpu;
        let end = Native::insn_addr() + b.len() as u32;
        let sites = std::collections::HashSet::new();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut fetch = |pc: u32| if pc >= end { Err(Stop::Smc) } else { cpu.fetch(pc) };
            let f = super::recomp::build(&*isa, &mut fetch, Native::insn_addr(), mode, &sites, false).unwrap().func;
            let mut ctx = cranelift_codegen::Context::for_function(f);
            let c = ctx.compile(&*isa, &mut Default::default()).map_err(|e| format!("{:?}", e.inner))?;
            if !c.buffer.relocs().is_empty() {
                return Err("relocalisations".to_string());
            }
            Ok(())
        }));
        *n += 1;
        let err = match r {
            Ok(Ok(())) => return,
            Ok(Err(e)) => e,
            Err(p) => p.downcast_ref::<String>().cloned().or(p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default(),
        };
        *bad += 1;
        if *bad < 12 {
            println!("{what} {b:02x?} : {}", err.chars().take(160).collect::<String>());
        }
    };
    let modes = [super::recomp::Mode { ctl: 2, ..Default::default() }, super::recomp::Mode { ctl: 0, ..Default::default() }, super::recomp::Mode { ctl: 0xE, single: true, ..Default::default() }, super::recomp::Mode { fslow: true, sslow: true, ..Default::default() }];
    for f in forms() {
        for k in 0..6 {
            if let Some((b, _)) = encode(&f, &mut rng) {
                code_of(&mut t, &b, modes[k % 4], format!("{} {:x}", f.family, f.op), &mut n, &mut bad);
            }
        }
    }
    for kind in [0, 1, 2, 3] {
        for _ in 0..150 {
            let mut d = 0;
            let b: Vec<u8> = (0..20).filter_map(|_| seq_insn(kind, &mut d, &mut rng)).flatten().collect();
            code_of(&mut t, &b, modes[0], format!("suite {kind}"), &mut n, &mut bad);
        }
    }
    println!("ARM64 : {n} régions compilées, {bad} refusées");
    assert_eq!(bad, 0);
}
