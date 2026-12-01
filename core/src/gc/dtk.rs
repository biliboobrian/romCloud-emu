//! Musique lue directement du disque (ADPCM du lecteur, 32 octets pour 28 échantillons stéréo).
use super::disc::Disc;

#[derive(Default)]
pub struct Stream {
    /// Lecture permise par AI.
    pub playing: bool,
    pub on: bool,
    pub pos: u64,
    pub start: u64,
    pub len: u32,
    next: Option<(u64, u32)>,
    stop: bool,
    h: [[i32; 2]; 2],
    buf: Vec<[i16; 2]>,
    at: usize,
}

impl Stream {
    pub fn queue(&mut self, off: u64, len: u32) {
        self.stop = false;
        self.next = Some((off, len));
        if !self.on {
            self.begin(off, len);
        }
    }
    pub fn stop_at_end(&mut self) {
        self.stop = true;
    }
    pub fn cancel(&mut self) {
        self.on = false;
        self.next = None;
    }
    fn begin(&mut self, off: u64, len: u32) {
        self.on = true;
        self.start = off;
        self.pos = off;
        self.len = len;
        self.h = [[0; 2]; 2];
        self.buf.clear();
        self.at = 0;
    }
    /// Échantillon suivant.
    pub fn sample(&mut self, disc: &mut Option<Disc>) -> [i16; 2] {
        if !self.playing || (!self.on && self.at >= self.buf.len()) {
            return [0; 2];
        }
        if self.at >= self.buf.len() {
            let mut b = [0u8; 32];
            if !disc.as_mut().is_some_and(|d| d.read(self.pos, &mut b).is_ok()) {
                self.on = false;
                return [0; 2];
            }
            self.buf.clear();
            self.at = 0;
            for x in &b[4..32] {
                let l = decode(&mut self.h[0], b[0], x & 15);
                let r = decode(&mut self.h[1], b[1], x >> 4);
                self.buf.push([l, r]);
            }
            self.pos += 32;
            if self.pos >= self.start + self.len as u64 {
                match self.next {
                    Some((o, n)) if !self.stop => {
                        let keep = std::mem::take(&mut self.buf);
                        self.begin(o, n);
                        self.buf = keep;
                    }
                    _ => {
                        self.on = false;
                        self.stop = false;
                    }
                }
            }
        }
        self.at += 1;
        self.buf[self.at - 1]
    }
}

fn decode(h: &mut [i32; 2], head: u8, n: u8) -> i16 {
    let s = (((n as i32) << 28 >> 28) << 12 >> (head & 15)) << 6;
    let (a, b) = [(0, 0), (0x3C, 0), (0x73, 0x34), (0x62, 0x37)][(head >> 4 & 3) as usize];
    let p = ((h[0] * a - h[1] * b + 0x20) >> 6).clamp(-0x20_0000, 0x1F_FFFF);
    let v = s + p;
    h[1] = h[0];
    h[0] = v;
    ((v + 0x20) >> 6).clamp(-32768, 32767) as i16
}
