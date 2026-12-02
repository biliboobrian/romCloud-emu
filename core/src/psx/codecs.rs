//! Décompresseurs des images CHD : inflate, LZMA, FLAC, et l'arbre de Huffman du plan des blocs.
//! Rien n'est cru sur parole : toute donnée incohérente rend une erreur (None).

/// Bits lus du poids fort au poids faible (FLAC, plan des CHD).
pub struct BitsMsb<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> BitsMsb<'a> {
    pub fn new(d: &'a [u8]) -> Self {
        BitsMsb { d, pos: 0 }
    }
    /// 32 bits à partir de la position (zéros après la fin).
    #[inline]
    fn window(&self) -> u32 {
        let i = self.pos >> 3;
        let mut w = 0u64;
        if i + 8 <= self.d.len() {
            w = u64::from_be_bytes(self.d[i..i + 8].try_into().unwrap());
        } else {
            for k in 0..8 {
                w = w << 8 | self.d.get(i + k).copied().unwrap_or(0) as u64;
            }
        }
        ((w << (self.pos & 7)) >> 32) as u32
    }
    #[inline]
    pub fn peek(&self, n: u32) -> u32 {
        if n == 0 {
            0
        } else {
            self.window() >> (32 - n)
        }
    }
    #[inline]
    pub fn skip(&mut self, n: u32) {
        self.pos += n as usize;
    }
    #[inline]
    pub fn read(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.pos += n as usize;
        v
    }
    #[inline]
    fn signed(&mut self, n: u32) -> i32 {
        if n == 0 {
            return 0;
        }
        let v = self.read(n);
        ((v << (32 - n)) as i32) >> (32 - n)
    }
    #[inline]
    fn unary(&mut self) -> Option<u32> {
        let mut n = 0;
        loop {
            let w = self.window();
            if w != 0 {
                let z = w.leading_zeros();
                self.pos += z as usize + 1;
                return Some(n + z);
            }
            n += 32;
            self.pos += 32;
            if self.pos > self.d.len() * 8 + 64 {
                return None;
            }
        }
    }
    fn align(&mut self) {
        self.pos = (self.pos + 7) & !7;
    }
    pub fn bytes_used(&self) -> usize {
        self.pos.div_ceil(8)
    }
    pub fn overrun(&self) -> bool {
        self.pos > self.d.len() * 8
    }
}

/// Arbre de Huffman des CHD (16 symboles, 8 bits au plus) : table de 256 entrées (symbole, longueur).
pub struct ChdHuffman {
    table: [(u8, u8); 256],
}

impl ChdHuffman {
    pub fn import_rle(b: &mut BitsMsb) -> Option<ChdHuffman> {
        let mut bits = [0u32; 16];
        let mut i = 0;
        while i < 16 {
            let n = b.read(4);
            if n != 1 {
                bits[i] = n;
                i += 1;
            } else {
                let n = b.read(4);
                if n == 1 {
                    bits[i] = 1;
                    i += 1;
                } else {
                    let rep = b.read(4) + 3;
                    for _ in 0..rep {
                        *bits.get_mut(i)? = n;
                        i += 1;
                    }
                }
            }
        }
        let mut histo = [0u32; 33];
        for &n in &bits {
            if n > 8 {
                return None;
            }
            histo[n as usize] += 1;
        }
        let mut start = 0;
        for n in (1..=32).rev() {
            let next = (start + histo[n]) >> 1;
            histo[n] = start;
            start = next;
        }
        let mut table = [(0u8, 0u8); 256];
        for (s, &n) in bits.iter().enumerate() {
            if n > 0 {
                let code = histo[n as usize];
                histo[n as usize] += 1;
                let sh = 8 - n;
                for k in 0..1usize << sh {
                    *table.get_mut(((code as usize) << sh) + k)? = (s as u8, n as u8);
                }
            }
        }
        Some(ChdHuffman { table })
    }
    pub fn decode(&self, b: &mut BitsMsb) -> u8 {
        let (s, n) = self.table[b.peek(8) as usize];
        b.skip(n as u32);
        s
    }
}

/// Codes canoniques des CHD : table (symbole, longueur) des codes d'au plus `bits` bits.
fn canonical(len: &[u8], bits: u32) -> Option<Vec<(u8, u8)>> {
    let mut first = [0u32; 18];
    for &n in len {
        if n as u32 > bits {
            return None;
        }
        first[n as usize] += (n > 0) as u32;
    }
    let mut start = 0;
    for n in (1..=bits as usize).rev() {
        let next = (start + first[n]) >> 1;
        first[n] = start;
        start = next;
    }
    let mut table = vec![(0u8, 0u8); 1 << bits];
    for (s, &n) in len.iter().enumerate().filter(|(_, &n)| n > 0) {
        let at = (first[n as usize] as usize) << (bits - n as u32);
        first[n as usize] += 1;
        table.get_mut(at..at + (1 << (bits - n as u32)))?.fill((s as u8, n));
    }
    Some(table)
}

fn symbol(b: &mut BitsMsb, t: &[(u8, u8)], bits: u32) -> Option<u8> {
    let (s, n) = t[b.peek(bits) as usize];
    b.skip(n as u32);
    (n > 0).then_some(s)
}

/// Codec « huff » : octets en codes de Huffman, longueurs elles-mêmes codées.
pub fn huff(src: &[u8], out: &mut [u8]) -> Option<()> {
    let mut b = BitsMsb::new(src);
    let mut small = [0u8; 24];
    small[0] = b.read(3) as u8;
    for i in b.read(3) as usize + 1..24 {
        let n = b.read(3);
        if n == 7 {
            break;
        }
        small[i] = n as u8;
    }
    let t = canonical(&small, 6)?;
    let mut len = [0u8; 256];
    let (mut i, mut last) = (0, 0);
    while i < 256 {
        match symbol(&mut b, &t, 6)? {
            0 => {
                let mut n = b.read(3) as usize + 2;
                if n == 9 {
                    n += b.read(8) as usize;
                }
                let end = (i + n).min(256);
                len[i..end].fill(last);
                i = end;
            }
            v => {
                last = v - 1;
                len[i] = last;
                i += 1;
            }
        }
    }
    let t = canonical(&len, 16)?;
    for o in out.iter_mut() {
        *o = symbol(&mut b, &t, 16)?;
    }
    (!b.overrun()).then_some(())
}

/// Codec « flac » : un octet (boutisme), puis des trames FLAC 16 bits stéréo.
pub fn flac(src: &[u8], out: &mut [u8]) -> Option<()> {
    flac_be(src.get(1..)?, out)?;
    match src[0] {
        b'L' => out.chunks_exact_mut(2).for_each(|c| c.swap(0, 1)),
        b'B' => {}
        _ => return None,
    }
    Some(())
}

/// Codec « zstd ».
pub fn zstd(src: &[u8], out: &mut [u8]) -> Option<()> {
    use std::io::Read;
    ruzstd::decoding::StreamingDecoder::new(src).ok()?.read_exact(out).ok()
}

// --- inflate ---

struct Huff {
    /// Codes d'au plus 10 bits : symbole << 4 | longueur ; 0 : plus long.
    fast: Vec<u16>,
    count: [u16; 16],
    symbol: Vec<u16>,
}

impl Huff {
    fn new(len: &[u8]) -> Huff {
        let mut count = [0u16; 16];
        for &l in len {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..15 {
            offs[i + 1] = offs[i] + count[i];
        }
        let mut symbol = vec![0u16; len.len()];
        let mut next = [0u32; 16];
        let mut code = 0;
        for i in 1..16 {
            code = (code + count[i - 1] as u32) << 1;
            next[i] = code;
        }
        let mut fast = vec![0u16; 1024];
        for (s, &l) in len.iter().enumerate() {
            if l != 0 {
                symbol[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
                let c = next[l as usize];
                next[l as usize] += 1;
                if l <= 10 && c < 1 << l {
                    let mut k = (c.reverse_bits() >> (32 - l)) as usize;
                    while k < 1024 {
                        fast[k] = (s as u16) << 4 | l as u16;
                        k += 1 << l;
                    }
                }
            }
        }
        Huff { fast, count, symbol }
    }
}

struct BitsLsb<'a> {
    d: &'a [u8],
    at: usize,
    hold: u64,
    n: u32,
}

impl BitsLsb<'_> {
    #[inline]
    fn fill(&mut self) {
        while self.n <= 48 {
            let b = self.d.get(self.at).copied().unwrap_or(0);
            self.at += 1;
            self.hold |= (b as u64) << self.n;
            self.n += 8;
        }
    }
    #[inline]
    fn bits(&mut self, n: u32) -> u32 {
        self.fill();
        let v = (self.hold & ((1u64 << n) - 1)) as u32;
        self.hold >>= n;
        self.n -= n;
        v
    }
    #[inline]
    fn sym(&mut self, h: &Huff) -> Option<u32> {
        self.fill();
        let e = h.fast[(self.hold & 1023) as usize];
        if e != 0 {
            let l = (e & 15) as u32;
            self.hold >>= l;
            self.n -= l;
            return Some((e >> 4) as u32);
        }
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for l in 1..16 {
            code |= (self.hold & 1) as i32;
            self.hold >>= 1;
            self.n -= 1;
            let c = h.count[l] as i32;
            if code - c < first {
                return h.symbol.get((index + code - first) as usize).map(|&s| s as u32);
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        None
    }
}

/// Deflate sans en-tête, dans `out` (taille connue).
pub fn inflate(src: &[u8], out: &mut [u8]) -> Option<()> {
    const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
    const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    const DBASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
    const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
    let mut b = BitsLsb { d: src, at: 0, hold: 0, n: 0 };
    let mut o = 0;
    loop {
        let last = b.bits(1);
        match b.bits(2) {
            0 => {
                let drop = b.n & 7;
                b.bits(drop);
                let len = b.bits(16) as usize;
                b.bits(16);
                if o + len > out.len() || len > src.len() {
                    return None;
                }
                for _ in 0..len {
                    out[o] = b.bits(8) as u8;
                    o += 1;
                }
            }
            kind @ (1 | 2) => {
                let (lit, dist) = if kind == 1 {
                    let mut l = [8u8; 288];
                    l[144..256].fill(9);
                    l[256..280].fill(7);
                    (Huff::new(&l), Huff::new(&[5u8; 30]))
                } else {
                    let nl = b.bits(5) as usize + 257;
                    let nd = b.bits(5) as usize + 1;
                    let nc = b.bits(4) as usize + 4;
                    let mut l = [0u8; 19];
                    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    for &i in &ORDER[..nc] {
                        l[i] = b.bits(3) as u8;
                    }
                    let h = Huff::new(&l);
                    let mut lens = [0u8; 320];
                    let mut i = 0;
                    while i < nl + nd {
                        let (v, n) = match b.sym(&h)? {
                            16 => (*lens.get(i.checked_sub(1)?)?, 3 + b.bits(2)),
                            17 => (0, 3 + b.bits(3)),
                            18 => (0, 11 + b.bits(7)),
                            s => (s as u8, 1),
                        };
                        for _ in 0..n {
                            *lens.get_mut(i)? = v;
                            i += 1;
                        }
                    }
                    (Huff::new(&lens[..nl]), Huff::new(&lens[nl..nl + nd]))
                };
                loop {
                    let s = b.sym(&lit)?;
                    if s < 256 {
                        *out.get_mut(o)? = s as u8;
                        o += 1;
                    } else if s == 256 {
                        break;
                    } else {
                        let i = s as usize - 257;
                        let len = *LBASE.get(i)? as usize + b.bits(LEXT[i] as u32) as usize;
                        let d = b.sym(&dist)? as usize;
                        let dist = *DBASE.get(d)? as usize + b.bits(DEXT[d] as u32) as usize;
                        if dist > o || o + len > out.len() {
                            return None;
                        }
                        for _ in 0..len {
                            out[o] = out[o - dist];
                            o += 1;
                        }
                    }
                }
            }
            _ => return None,
        }
        if b.at > src.len() + 8 {
            return None;
        }
        if last != 0 {
            return (o == out.len()).then_some(());
        }
    }
}

// --- LZMA ---

struct Rc<'a> {
    d: &'a [u8],
    at: usize,
    range: u32,
    code: u32,
}

impl Rc<'_> {
    #[inline(always)]
    fn norm(&mut self) {
        if self.range < 1 << 24 {
            self.range <<= 8;
            self.code = self.code << 8 | self.d.get(self.at).copied().unwrap_or(0) as u32;
            self.at += 1;
        }
    }
    #[inline(always)]
    fn bit(&mut self, p: &mut u16) -> u32 {
        self.norm();
        let bound = (self.range >> 11) * *p as u32;
        if self.code < bound {
            self.range = bound;
            *p += (2048 - *p) >> 5;
            0
        } else {
            self.range -= bound;
            self.code -= bound;
            *p -= *p >> 5;
            1
        }
    }
    #[inline]
    fn tree(&mut self, p: &mut [u16], bits: u32) -> u32 {
        let mut m = 1;
        for _ in 0..bits {
            m = m << 1 | self.bit(&mut p[m as usize]);
        }
        m - (1 << bits)
    }
    #[inline]
    fn reverse(&mut self, p: &mut [u16], base: usize, bits: u32) -> u32 {
        let (mut m, mut v) = (1usize, 0);
        for i in 0..bits {
            let b = self.bit(&mut p[base + m]);
            m = m << 1 | b as usize;
            v |= b << i;
        }
        v
    }
    fn direct(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            self.norm();
            self.range >>= 1;
            let t = (self.code >= self.range) as u32;
            if t != 0 {
                self.code -= self.range;
            }
            v = v << 1 | t;
        }
        v
    }
}

struct LenDec {
    choice: [u16; 2],
    low: [[u16; 8]; 16],
    mid: [[u16; 8]; 16],
    high: [u16; 256],
}
impl LenDec {
    fn new() -> LenDec {
        LenDec { choice: [1024; 2], low: [[1024; 8]; 16], mid: [[1024; 8]; 16], high: [1024; 256] }
    }
    fn decode(&mut self, rc: &mut Rc, ps: usize) -> u32 {
        if rc.bit(&mut self.choice[0]) == 0 {
            rc.tree(&mut self.low[ps], 3)
        } else if rc.bit(&mut self.choice[1]) == 0 {
            8 + rc.tree(&mut self.mid[ps], 3)
        } else {
            16 + rc.tree(&mut self.high, 8)
        }
    }
}

/// LZMA sans en-tête (lc 3, lp 0, pb 2), dans `out` (taille connue).
pub fn lzma(src: &[u8], out: &mut [u8]) -> Option<()> {
    if src.len() < 5 {
        return None;
    }
    let mut rc = Rc { d: src, at: 5, range: u32::MAX, code: u32::from_be_bytes(src[1..5].try_into().unwrap()) };
    let mut lit = vec![1024u16; 0x300 << 3];
    let mut is_match = [[1024u16; 4]; 12];
    let mut is_rep = [1024u16; 12];
    let mut g0 = [1024u16; 12];
    let mut g1 = [1024u16; 12];
    let mut g2 = [1024u16; 12];
    let mut rep0l = [[1024u16; 4]; 12];
    let mut slots = [[1024u16; 64]; 4];
    let mut spec = [1024u16; 128];
    let mut align = [1024u16; 16];
    let mut len_d = LenDec::new();
    let mut rep_d = LenDec::new();
    let mut st = 0usize;
    let mut rep = [0usize; 4];
    let mut o = 0;
    while o < out.len() {
        if rc.at > src.len() + 8 {
            return None;
        }
        let ps = o & 3;
        if rc.bit(&mut is_match[st][ps]) == 0 {
            let prev = if o > 0 { out[o - 1] as usize } else { 0 };
            let p = &mut lit[0x300 * (prev >> 5)..][..0x300];
            let mut s = 1usize;
            if st >= 7 {
                let mut m = *out.get(o.checked_sub(rep[0] + 1)?)? as usize;
                while s < 0x100 {
                    let mb = m >> 7 & 1;
                    m <<= 1;
                    let b = rc.bit(&mut p[((1 + mb) << 8) + s]) as usize;
                    s = s << 1 | b;
                    if mb != b {
                        break;
                    }
                }
            }
            while s < 0x100 {
                s = s << 1 | rc.bit(&mut p[s]) as usize;
            }
            out[o] = s as u8;
            o += 1;
            st = match st {
                0..=3 => 0,
                4..=9 => st - 3,
                _ => st - 6,
            };
            continue;
        }
        let len;
        if rc.bit(&mut is_rep[st]) == 0 {
            rep = [rep[0], rep[0], rep[1], rep[2]];
            len = len_d.decode(&mut rc, ps) as usize;
            st = if st < 7 { 7 } else { 10 };
            let slot = rc.tree(&mut slots[len.min(3)], 6);
            let dist = if slot < 4 {
                slot
            } else {
                let n = (slot >> 1) - 1;
                let base = (2 | slot & 1) << n;
                if slot < 14 {
                    base + rc.reverse(&mut spec, (base - slot) as usize, n)
                } else {
                    let hi = rc.direct(n - 4) << 4;
                    base.wrapping_add(hi).wrapping_add(rc.reverse(&mut align, 0, 4))
                }
            };
            if dist == u32::MAX {
                return None;
            }
            rep[0] = dist as usize;
        } else {
            if rc.bit(&mut g0[st]) == 0 {
                if rc.bit(&mut rep0l[st][ps]) == 0 {
                    st = if st < 7 { 9 } else { 11 };
                    out[o] = *out.get(o.checked_sub(rep[0] + 1)?)?;
                    o += 1;
                    continue;
                }
            } else if rc.bit(&mut g1[st]) == 0 {
                rep = [rep[1], rep[0], rep[2], rep[3]];
            } else if rc.bit(&mut g2[st]) == 0 {
                rep = [rep[2], rep[0], rep[1], rep[3]];
            } else {
                rep = [rep[3], rep[0], rep[1], rep[2]];
            }
            len = rep_d.decode(&mut rc, ps) as usize;
            st = if st < 7 { 8 } else { 11 };
        }
        let len = (len + 2).min(out.len() - o);
        let d = rep[0] + 1;
        if d > o {
            return None;
        }
        for _ in 0..len {
            out[o] = out[o - d];
            o += 1;
        }
    }
    Some(())
}

// --- FLAC ---

/// Trames FLAC (16 bits stéréo, sans en-tête de flux) : `out` rempli en gros-boutiste ; rend les octets lus.
pub fn flac_be(src: &[u8], out: &mut [u8]) -> Option<usize> {
    let total = out.len() / 4;
    let mut done = 0;
    let mut b = BitsMsb::new(src);
    let mut ch = [Vec::new(), Vec::new()];
    while done < total {
        let at = b.bytes_used();
        if b.read(14) != 0x3FFE {
            return None;
        }
        b.read(2);
        let bs = b.read(4);
        let sr = b.read(4);
        let mode = b.read(4);
        let bits = b.read(3);
        b.read(1);
        // Numéro (UTF-8).
        let first = b.read(8);
        for _ in 1..(first as u8).leading_ones().max(1) {
            b.read(8);
        }
        let n = match bs {
            1 => 192,
            2..=5 => 576 << (bs - 2),
            6 => b.read(8) as usize + 1,
            7 => b.read(16) as usize + 1,
            8..=15 => 256 << (bs - 8),
            _ => return None,
        };
        match sr {
            12 => b.skip(8),
            13 | 14 => b.skip(16),
            _ => {}
        }
        b.read(8);
        let bps = match bits {
            0 | 4 => 16,
            _ => return None,
        };
        if mode == 0 || mode > 10 || (mode < 8 && mode != 1) {
            return None;
        }
        for c in 0..2 {
            let extra = matches!((mode, c), (8, 1) | (9, 0) | (10, 1)) as u32;
            let v = &mut ch[c];
            v.clear();
            v.resize(n, 0i32);
            subframe(&mut b, v, bps + extra)?;
        }
        b.align();
        let end = b.bytes_used();
        let crc = b.read(16);
        if cfg!(test) {
            // Essais : somme de contrôle de la trame.
            let mut c = 0u32;
            for &x in &src[at..end] {
                c ^= (x as u32) << 8;
                for _ in 0..8 {
                    c = if c & 0x8000 != 0 { (c << 1 ^ 0x8005) & 0xFFFF } else { c << 1 };
                }
            }
            assert_eq!(c, crc, "trame FLAC");
        }
        if b.overrun() {
            return None;
        }
        for i in 0..n.min(total - done) {
            let (a, d) = (ch[0][i], ch[1][i]);
            let (l, r) = match mode {
                8 => (a, a.wrapping_sub(d)),
                9 => (a.wrapping_add(d), d),
                10 => {
                    let m = a << 1 | d & 1;
                    (m.wrapping_add(d) >> 1, m.wrapping_sub(d) >> 1)
                }
                _ => (a, d),
            };
            let p = (done + i) * 4;
            out[p..p + 2].copy_from_slice(&(l as i16).to_be_bytes());
            out[p + 2..p + 4].copy_from_slice(&(r as i16).to_be_bytes());
        }
        done += n;
    }
    Some(b.bytes_used())
}

fn subframe(b: &mut BitsMsb, v: &mut [i32], bps: u32) -> Option<()> {
    b.read(1);
    let kind = b.read(6);
    let wasted = if b.read(1) != 0 { b.unary()? + 1 } else { 0 };
    let bps = bps.checked_sub(wasted)?;
    match kind {
        0 => {
            let x = b.signed(bps);
            v.fill(x);
        }
        1 => {
            for x in v.iter_mut() {
                *x = b.signed(bps);
            }
        }
        8..=12 => {
            let order = kind as usize - 8;
            if order > v.len() {
                return None;
            }
            for x in &mut v[..order] {
                *x = b.signed(bps);
            }
            residual(b, v, order)?;
            for i in order..v.len() {
                let p = match order {
                    0 => 0,
                    1 => v[i - 1],
                    2 => v[i - 1].wrapping_mul(2).wrapping_sub(v[i - 2]),
                    3 => v[i - 1].wrapping_sub(v[i - 2]).wrapping_mul(3).wrapping_add(v[i - 3]),
                    _ => v[i - 1].wrapping_add(v[i - 3]).wrapping_mul(4).wrapping_sub(v[i - 2].wrapping_mul(6)).wrapping_sub(v[i - 4]),
                };
                v[i] = v[i].wrapping_add(p);
            }
        }
        32..=63 => {
            let order = kind as usize - 31;
            if order > v.len() {
                return None;
            }
            for x in &mut v[..order] {
                *x = b.signed(bps);
            }
            let prec = b.read(4) + 1;
            let shift = b.signed(5);
            if shift < 0 || prec > 15 {
                return None;
            }
            let mut coef = [0i64; 32];
            for c in &mut coef[..order] {
                *c = b.signed(prec) as i64;
            }
            residual(b, v, order)?;
            for i in order..v.len() {
                let mut s = 0i64;
                for (k, c) in coef[..order].iter().enumerate() {
                    s += c * v[i - 1 - k] as i64;
                }
                v[i] = v[i].wrapping_add((s >> shift) as i32);
            }
        }
        _ => return None,
    }
    if wasted > 0 {
        for x in v.iter_mut() {
            *x <<= wasted;
        }
    }
    Some(())
}

fn residual(b: &mut BitsMsb, v: &mut [i32], order: usize) -> Option<()> {
    let method = b.read(2);
    if method > 1 {
        return None;
    }
    let (pbits, esc) = if method == 0 { (4, 15) } else { (5, 31) };
    let po = b.read(4);
    let per = v.len() >> po;
    let mut i = order;
    for p in 0..1usize << po {
        let end = if po == 0 { v.len() } else { per * (p + 1) };
        let k = b.read(pbits);
        if end > v.len() || (p > 0 && end < i) {
            return None;
        }
        if k == esc {
            let n = b.read(5);
            while i < end {
                v[i] = b.signed(n);
                i += 1;
            }
        } else {
            while i < end {
                let q = b.unary()?;
                let u = q << k | b.read(k);
                v[i] = (u >> 1) as i32 ^ -((u & 1) as i32);
                i += 1;
            }
        }
    }
    Some(())
}
