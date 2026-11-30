//! Fonctions Xc* sans clé de console : SHA-1, HMAC, RC4 (le jeu fournit ses propres données).

#[derive(Clone)]
pub struct Sha1 {
    h: [u32; 5],
    buf: Vec<u8>,
    len: u64,
}

impl Default for Sha1 {
    fn default() -> Self {
        Sha1 { h: [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0], buf: Vec::new(), len: 0 }
    }
}

impl Sha1 {
    pub fn update(&mut self, d: &[u8]) {
        self.len += d.len() as u64;
        self.buf.extend_from_slice(d);
        let n = self.buf.len() / 64 * 64;
        for k in (0..n).step_by(64) {
            let mut b = [0u8; 64];
            b.copy_from_slice(&self.buf[k..k + 64]);
            self.block(&b);
        }
        self.buf.drain(..n);
    }
    fn block(&mut self, b: &[u8; 64]) {
        let mut w = [0u32; 80];
        for k in 0..16 {
            w[k] = u32::from_be_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
        }
        for k in 16..80 {
            w[k] = (w[k - 3] ^ w[k - 8] ^ w[k - 14] ^ w[k - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = self.h;
        for (k, x) in w.iter().enumerate() {
            let (f, q) = match k / 20 {
                0 => ((b & c) | (!b & d), 0x5A82_7999),
                1 => (b ^ c ^ d, 0x6ED9_EBA1),
                2 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(q).wrapping_add(*x);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        for (h, v) in self.h.iter_mut().zip([a, b, c, d, e]) {
            *h = h.wrapping_add(v);
        }
    }
    pub fn finish(mut self) -> [u8; 20] {
        let bits = self.len * 8;
        let mut p = vec![0x80u8];
        while (self.buf.len() + p.len()) % 64 != 56 {
            p.push(0);
        }
        p.extend_from_slice(&bits.to_be_bytes());
        self.update(&p);
        let mut o = [0; 20];
        for (k, h) in self.h.iter().enumerate() {
            o[4 * k..4 * k + 4].copy_from_slice(&h.to_be_bytes());
        }
        o
    }
}

pub fn hmac(key: &[u8], data: &[&[u8]]) -> [u8; 20] {
    let mut k = [0u8; 64];
    let n = key.len().min(64);
    k[..n].copy_from_slice(&key[..n]);
    let mut i = Sha1::default();
    i.update(&k.map(|b| b ^ 0x36));
    for d in data {
        i.update(d);
    }
    let h = i.finish();
    let mut o = Sha1::default();
    o.update(&k.map(|b| b ^ 0x5C));
    o.update(&h);
    o.finish()
}

#[test]
fn sha1_vectors() {
    let hex = |d: [u8; 20]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let mut s = Sha1::default();
    s.update(b"abc");
    assert_eq!(hex(s.finish()), "a9993e364706816aba3e25717850c26c9cd0d89d");
    assert_eq!(hex(hmac(b"Jefe", &[b"what do ya want ", b"for nothing?"])), "effcdf6ae5eb2fa2d27416d5f184df9c259a7c79");
}
