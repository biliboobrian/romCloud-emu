//! Codecs : ATRAC3 / ATRAC3+ (durées exactes, son muet), films (sautés).
use super::*;

#[derive(Clone, Default)]
pub struct Atrac {
    pub plus: bool,
    pub channels: u32,
    pub rate: u32,
    pub align: u32,
    pub bitrate: u32,
    pub data_off: u32,
    pub data_size: u32,
    pub first: u32,
    pub end: u32,
    pub loop_start: u32,
    pub loop_end: u32,
    pub loops: i32,
    pub loop_num: i32,
    pub pos: u32,
    pub buf: u32,
    pub buf_size: u32,
    /// Octets du fichier déjà placés par le programme.
    pub loaded: u32,
    pub file_size: u32,
    pub write: u32,
    pub out_ch: u32,
    pub set: bool,
}

/// Film en cours : paquets lus, unités d'image et de son (date, paquet).
#[derive(Default)]
pub struct Mpeg {
    ring: u32,
    written: u32,
    video: std::collections::VecDeque<(u64, u32)>,
    audio: std::collections::VecDeque<(u64, u32)>,
    last_v: Option<u64>,
    last_a: Option<u64>,
}

pub struct Media {
    pub m: Mpeg,
    pub atrac: Vec<Option<Atrac>>,
    pub mpeg: u32,
    pub psmf_status: u32,
}
impl Media {
    pub fn new() -> Media {
        Media { m: Mpeg::default(), atrac: vec![None; 6], mpeg: 0, psmf_status: 0 }
    }
}

const BAD_ID: u32 = 0x8063_0005;
const NO_DATA: u32 = 0x8063_0010;

impl Atrac {
    fn frame(&self) -> u32 {
        if self.plus {
            2048
        } else {
            1024
        }
    }
    fn parse(p: &Psp, a: u32, size: u32) -> Option<Atrac> {
        if p.mem.r32(a) != 0x4646_4952 {
            return None;
        }
        let mut t = Atrac { loop_end: u32::MAX, loop_start: u32::MAX, out_ch: 2, set: true, ..Default::default() };
        t.file_size = p.mem.r32(a + 4) + 8;
        let mut o = 12;
        let mut fact = 0;
        while o + 8 <= size.max(64) {
            let (id, n) = (p.mem.r32(a + o), p.mem.r32(a + o + 4));
            let b = a + o + 8;
            match &id.to_le_bytes() {
                b"fmt " => {
                    let tag = p.mem.r16(b);
                    t.plus = tag != 0x270;
                    t.channels = p.mem.r16(b + 2) as u32;
                    t.rate = p.mem.r32(b + 4);
                    t.bitrate = p.mem.r32(b + 8) * 8 / 1000;
                    t.align = p.mem.r16(b + 12) as u32;
                }
                b"fact" => {
                    fact = p.mem.r32(b);
                    t.first = if n >= 8 { p.mem.r32(b + 4) } else { 0 };
                }
                b"smpl" => {
                    if p.mem.r32(b + 28) > 0 {
                        t.loop_start = p.mem.r32(b + 36 + 8);
                        t.loop_end = p.mem.r32(b + 36 + 12);
                    }
                }
                b"data" => {
                    t.data_off = o + 8;
                    t.data_size = n;
                    break;
                }
                _ => {}
            }
            o += 8 + n + (n & 1);
        }
        if t.align == 0 || t.data_off == 0 {
            return None;
        }
        let total = t.data_size / t.align * t.frame();
        t.end = if fact > 0 { fact } else { total };
        if t.loop_start != u32::MAX {
            t.loop_start = t.loop_start.saturating_sub(t.first);
            t.loop_end = t.loop_end.saturating_sub(t.first);
        }
        Some(t)
    }
    /// Position dans le fichier de la trame qui contient l'échantillon `s`.
    fn offset(&self, s: u32) -> u32 {
        self.data_off + (s + self.first) / self.frame() * self.align
    }
}

fn at(p: &mut Psp, id: u32) -> Option<&mut Atrac> {
    p.k.media.atrac.get_mut(id as usize).and_then(|a| a.as_mut())
}
fn set_data(p: &mut Psp, id: u32, buf: u32, read: u32, size: u32) -> u32 {
    let Some(mut t) = Atrac::parse(p, buf, read) else { return 0x8063_0006 };
    t.buf = buf;
    t.buf_size = size;
    t.loaded = read.min(t.file_size);
    t.write = read % size.max(1);
    p.k.media.atrac[id as usize] = Some(t);
    0
}
fn alloc(p: &mut Psp) -> Option<u32> {
    let i = p.k.media.atrac.iter().position(|a| a.is_none())?;
    p.k.media.atrac[i] = Some(Atrac::default());
    Some(i as u32)
}
fn a_set_get(p: &mut Psp, half: bool) {
    let (buf, a1, a2) = (p.a(0), p.a(1), p.a(2));
    let (read, size) = if half { (a1, a2) } else { (a1, a1) };
    let Some(id) = alloc(p) else { return p.ret(0x8063_0003) };
    let r = set_data(p, id, buf, read, size);
    if r != 0 {
        p.k.media.atrac[id as usize] = None;
        return p.ret(r);
    }
    p.ret(id);
}
fn a_set(p: &mut Psp, half: bool) {
    let (id, buf, a1, a2) = (p.a(0), p.a(1), p.a(2), p.a(3));
    if at(p, id).is_none() {
        return p.ret(BAD_ID);
    }
    let (read, size) = if half { (a1, a2) } else { (a1, a1) };
    let r = set_data(p, id, buf, read, size);
    p.ret(r);
}
/// Trames restantes dans le tampon ; -1 : tout est chargé ; -2, -3 : boucle.
fn remain(t: &Atrac) -> i32 {
    if t.loaded >= t.file_size {
        // Fichier entier dans le tampon : -1, boucle ou non.
        return if t.buf_size < t.file_size && t.loop_end != u32::MAX && t.loops != 0 { -2 } else { -1 };
    }
    let off = t.offset(t.pos);
    if t.loaded <= off {
        0
    } else {
        ((t.loaded - off) / t.align) as i32
    }
}
fn a_decode(p: &mut Psp) {
    let (id, out, n, fin, rem) = (p.a(0), p.a(1), p.a(2), p.a(3), p.a(4));
    let Some(t) = at(p, id) else { return p.ret(BAD_ID) };
    if !t.set {
        return p.ret(NO_DATA);
    }
    if t.pos >= t.end {
        p.mem.w32(n, 0);
        p.mem.w32(fin, 1);
        return p.ret(0x8063_0024);
    }
    let f = t.frame();
    // Première trame partielle : alignée sur les trames du fichier.
    let skip = (t.pos + t.first) % f;
    let k = (f - skip).min(t.end - t.pos);
    if t.loaded < t.file_size && t.loaded < t.offset(t.pos) + t.align {
        p.mem.w32(n, 0);
        return p.ret(0x8063_0023);
    }
    let looping = t.loop_end != u32::MAX && t.loops != 0;
    t.pos += k;
    let mut done = 0;
    if looping && t.pos > t.loop_end {
        t.pos = t.loop_start;
        if t.loops > 0 {
            t.loops -= 1;
        }
    } else if t.pos >= t.end {
        done = 1;
    }
    let r = remain(t);
    let ch = 2;
    if out != 0 {
        p.mem.slice(out, k * 2 * ch).fill(0);
    }
    p.mem.w32(n, k);
    p.mem.w32(fin, done);
    if rem != 0 {
        p.mem.w32(rem, r as u32);
    }
    p.ret(0);
    p.eat_us(300);
}
/// Place libre du tampon circulaire : (adresse, octets, position dans le fichier).
fn stream(t: &Atrac) -> (u32, u32, u32) {
    if t.loaded >= t.file_size {
        return (t.buf, 0, 0);
    }
    let off = t.offset(t.pos).min(t.loaded);
    let used = t.loaded - off;
    let free = t.buf_size.saturating_sub(used);
    let w = t.write % t.buf_size.max(1);
    let n = free.min(t.buf_size - w).min(t.file_size - t.loaded);
    (t.buf + w, n / t.align.max(1) * t.align.max(1), t.loaded)
}
fn a_stream_info(p: &mut Psp) {
    let (id, w, n, o) = (p.a(0), p.a(1), p.a(2), p.a(3));
    let Some(t) = at(p, id) else { return p.ret(BAD_ID) };
    let s = stream(t);
    for (a, v) in [(w, s.0), (n, s.1), (o, s.2)] {
        if p.mem.valid(a) {
            p.mem.w32(a, v);
        }
    }
    p.ret(0);
}
fn a_add(p: &mut Psp) {
    let (id, n) = (p.a(0), p.a(1));
    let Some(t) = at(p, id) else { return p.ret(BAD_ID) };
    t.loaded = (t.loaded + n).min(t.file_size);
    t.write = (t.write + n) % t.buf_size.max(1);
    p.ret(0);
}
fn a_get(p: &mut Psp, f: impl Fn(&Atrac) -> u32) {
    let (id, o) = (p.a(0), p.a(1));
    let Some(t) = at(p, id) else { return p.ret(BAD_ID) };
    if !t.set {
        return p.ret(NO_DATA);
    }
    let v = f(t);
    p.mem.w32(o, v);
    p.ret(0);
}
fn a_reset(p: &mut Psp) {
    let (id, s) = (p.a(0), p.a(1));
    let Some(t) = at(p, id) else { return p.ret(BAD_ID) };
    t.pos = s.min(t.end);
    if t.loaded < t.file_size {
        // Flux : le programme recharge à partir de la trame voulue.
        t.loaded = t.offset(t.pos);
        t.write = 0;
        let n = p.a(2);
        let t = at(p, id).unwrap();
        t.loaded = (t.loaded + n).min(t.file_size);
        t.write = n % t.buf_size.max(1);
    }
    p.ret(0);
}
fn a_reset_info(p: &mut Psp) {
    let (id, s, o) = (p.a(0), p.a(1), p.a(2));
    let Some(t) = at(p, id) else { return p.ret(BAD_ID) };
    let all = t.loaded >= t.file_size;
    let v = if all { [t.buf, 0, 0, 0] } else { [t.buf, t.buf_size, t.align * 2, t.offset(s)] };
    for (i, x) in v.iter().enumerate() {
        p.mem.w32(o + 4 * i as u32, *x);
        p.mem.w32(o + 16 + 4 * i as u32, if i == 0 { v[0] } else { 0 });
    }
    p.ret(0);
}
fn a_release(p: &mut Psp) {
    let id = p.a(0);
    if at(p, id).is_none() {
        return p.ret(BAD_ID);
    }
    p.k.media.atrac[id as usize] = None;
    p.ret(0);
}
fn ok(p: &mut Psp) {
    p.ret(0);
}

// --- Films (sceMpeg, scePsmf) : flux annoncés vides ---

fn mpeg_create(p: &mut Psp) {
    let (m, data, size, ring) = (p.a(0), p.a(1), p.a(2), p.a(3));
    if size < 0x10000 {
        return p.ret(0x8061_0022);
    }
    let h = data + 0x30;
    p.mem.w32(m, h);
    p.mem.write(h, b"LIBMPEG\x00001\0");
    p.mem.w32(h + 12, u32::MAX);
    p.mem.w32(h + 16, ring);
    if ring != 0 {
        p.mem.w32(h + 20, p.mem.r32(ring + 20 + 4));
    }
    p.ret(0);
}
fn mpeg_ring(p: &mut Psp) {
    let (r, n, data, size, cb, arg) = (p.a(0), p.a(1), p.a(2), p.a(3), p.a(4), p.a(5));
    for (i, v) in [n, 0, 0, 0, 2048, data, cb, arg, data + n * 2048, 0, p.gp()].iter().enumerate() {
        p.mem.w32(r + 4 * i as u32, *v);
    }
    let _ = size;
    p.ret(0);
}

impl Mpeg {
    /// Lit un paquet de 2048 octets : dates des images et des sons.
    fn pack(&mut self, d: &[u8]) {
        let k = self.written;
        self.written += 1;
        let mut o = 0;
        while o + 6 <= d.len() {
            if d[o..o + 3] != [0, 0, 1] {
                return;
            }
            let id = d[o + 3];
            if id == 0xBA {
                o += 14 + (d.get(o + 13).copied().unwrap_or(0) & 7) as usize;
                continue;
            }
            let n = (d[o + 4] as usize) << 8 | d[o + 5] as usize;
            if (id & 0xF0 == 0xE0 || id == 0xBD) && o + 14 <= d.len() && d[o + 7] & 0x80 != 0 {
                let b = &d[o + 9..o + 14];
                let pts = ((b[0] as u64 >> 1 & 7) << 30) | (b[1] as u64) << 22 | (b[2] as u64 >> 1) << 15 | (b[3] as u64) << 7 | b[4] as u64 >> 1;
                let (q, last, step) = if id == 0xBD { (&mut self.audio, &mut self.last_a, 4180) } else { (&mut self.video, &mut self.last_v, 3003) };
                // Unités intermédiaires sans date propre.
                if let Some(l) = *last {
                    let mut t = l + step;
                    while t + step / 2 < pts && t < l + 90_000 {
                        q.push_back((t, k));
                        t += step;
                    }
                }
                q.push_back((pts, k));
                *last = Some(pts);
            }
            o += 6 + n;
        }
    }
    fn used(&self) -> u32 {
        let first = |q: &std::collections::VecDeque<(u64, u32)>| q.front().map(|x| x.1).unwrap_or(self.written);
        self.written - first(&self.video).min(first(&self.audio))
    }
}
fn ring_update(p: &mut Psp) {
    let m = &p.k.media.m;
    if m.ring != 0 {
        let (r, u, w) = (m.ring, m.used(), m.written);
        p.mem.w32(r + 4, w - u);
        p.mem.w32(r + 8, w);
        p.mem.w32(r + 12, u);
    }
}
fn ring_put(p: &mut Psp) {
    let (r, n, avail) = (p.a(0), p.a(1), p.a(2));
    if p.k.media.m.ring != r {
        p.k.media.m = Mpeg { ring: r, ..Default::default() };
    }
    let total = p.mem.r32(r).max(1);
    let free = total - p.k.media.m.used().min(total);
    let n = n.min(avail).min(free);
    if n == 0 {
        return p.ret(0);
    }
    let at = p.k.media.m.written % total;
    let n = n.min(total - at);
    let (data, cb, arg) = (p.mem.r32(r + 20), p.mem.r32(r + 24), p.mem.r32(r + 28));
    p.call_guest(cb, [data + at * 2048, n, arg, 0], ring_filled, data + at * 2048);
}
fn ring_filled(p: &mut Psp, n: u32, at: u32) {
    if (n as i32) < 0 {
        return p.ret(n);
    }
    for i in 0..n {
        let d = p.mem.slice(at + 2048 * i, 2048).to_vec();
        p.k.media.m.pack(&d);
    }
    ring_update(p);
    p.ret(n);
}
fn ring_free(p: &mut Psp) {
    let r = p.a(0);
    let total = p.mem.r32(r);
    let u = if p.k.media.m.ring == r { p.k.media.m.used() } else { 0 };
    p.ret(total.saturating_sub(u));
}
fn mpeg_au(p: &mut Psp, video: bool) {
    let au = p.a(2);
    let m = &mut p.k.media.m;
    let e = if video { m.video.pop_front() } else { m.audio.pop_front() };
    let Some((pts, _)) = e else { return p.ret(0x8061_8001) };
    p.mem.w32(au, (pts >> 32) as u32);
    p.mem.w32(au + 4, pts as u32);
    p.mem.w32(au + 8, (pts >> 32) as u32);
    p.mem.w32(au + 12, pts as u32);
    p.mem.w32(au + 20, if video { 2048 } else { 2112 });
    let attr = p.a(3);
    if p.mem.valid(attr) {
        p.mem.w32(attr, 1);
    }
    ring_update(p);
    p.ret(0);
}
fn mpeg_flush(p: &mut Psp) {
    let r = p.k.media.m.ring;
    p.k.media.m = Mpeg { ring: r, ..Default::default() };
    ring_update(p);
    p.ret(0);
}

impl Psp {
    pub fn mpeg_event(&mut self, id: u32) {
        if id & 0x8000_0000 != 0 {
            self.module_poll(id & 0x7FFF_FFFF);
        }
    }
}

pub const TABLE: &[(&str, F)] = &[
    ("sceAtracSetDataAndGetID", |p| a_set_get(p, false)),
    ("sceAtracSetHalfwayBufferAndGetID", |p| a_set_get(p, true)),
    ("0x0FAE370E sceAtracSetHalfwayBufferAndGetID", |p| a_set_get(p, true)),
    ("0x7A20E7AF sceAtracSetDataAndGetID", |p| a_set_get(p, false)),
    ("0x780F88D1 sceAtracGetAtracID", |p| {
        let v = alloc(p).unwrap_or(0x8063_0003);
        p.ret(v)
    }),
    ("0x0E2A73AB sceAtracSetData", |p| a_set(p, false)),
    ("0x3F6E26B5 sceAtracSetHalfwayBuffer", |p| a_set(p, true)),
    ("0x6A8C3CD5 sceAtracDecodeData", a_decode),
    ("0x5D268707 sceAtracGetStreamDataInfo", a_stream_info),
    ("0x7DB31251 sceAtracAddStreamData", a_add),
    ("0x9AE849A7 sceAtracGetRemainFrame", |p| a_get(p, |t| remain(t) as u32)),
    ("0xE23E3A35 sceAtracGetNextDecodePosition", |p| a_get(p, |t| t.pos + t.first)),
    ("0x36FAABFB sceAtracGetNextSample", |p| a_get(p, |t| (t.frame() - (t.pos + t.first) % t.frame()).min(t.end.saturating_sub(t.pos)))),
    ("0xD6A5F2F7 sceAtracGetMaxSample", |p| a_get(p, |t| t.frame())),
    ("0x31668BAA sceAtracGetChannel", |p| a_get(p, |t| t.channels)),
    ("0xB3B5D042 sceAtracGetOutputChannel", |p| a_get(p, |t| t.out_ch)),
    ("0xA554A158 sceAtracGetBitrate", |p| a_get(p, |t| t.bitrate)),
    ("0xA2BBA8BE sceAtracGetSoundSample", |p| {
        let (id, e, s, l) = (p.a(0), p.a(1), p.a(2), p.a(3));
        let Some(t) = at(p, id) else { return p.ret(BAD_ID) };
        let v = [t.end.wrapping_sub(1), t.loop_start, t.loop_end];
        for (a, v) in [e, s, l].into_iter().zip(v) {
            if a != 0 {
                p.mem.w32(a, v);
            }
        }
        p.ret(0)
    }),
    ("0x868120B5 sceAtracSetLoopNum", |p| {
        let (id, n) = (p.a(0), p.a(1) as i32);
        let Some(t) = at(p, id) else { return p.ret(BAD_ID) };
        if t.loop_end == u32::MAX {
            return p.ret(0x8063_0021);
        }
        t.loops = n;
        t.loop_num = n;
        p.ret(0)
    }),
    ("0xFAA4F89B sceAtracGetLoopStatus", |p| {
        let (id, n, s) = (p.a(0), p.a(1), p.a(2));
        let Some(t) = at(p, id) else { return p.ret(BAD_ID) };
        let (l, st) = (t.loops, (t.loop_end != u32::MAX) as u32);
        if n != 0 {
            p.mem.w32(n, l as u32);
        }
        if s != 0 {
            p.mem.w32(s, st);
        }
        p.ret(0)
    }),
    ("0x644E5607 sceAtracResetPlayPosition", a_reset),
    ("0xCA3CA3D2 sceAtracGetBufferInfoForReseting", a_reset_info),
    ("0x61EB33F5 sceAtracReleaseAtracID", a_release),
    ("0xE88F759B sceAtracGetInternalErrorInfo", |p| a_get(p, |_| 0)),
    ("0x83E85EA0 sceAtracGetSecondBufferInfo", |p| {
        let (a, b) = (p.a(1), p.a(2));
        p.mem.w32(a, 0);
        p.mem.w32(b, 0);
        p.ret(0x8063_0022)
    }),
    ("0x83BF7AFD sceAtracSetSecondBuffer", ok),
    ("0xD1F59FDB sceAtracStartEntry", ok),
    ("0xD5C28CC0 sceAtracEndEntry", ok),
    ("0x132F1ECA sceAtracReinit", ok),
    ("sceMpegInit", ok),
    ("sceMpegFinish", ok),
    ("sceMpegQueryMemSize", |p| p.ret(0x10000)),
    ("sceMpegRingbufferQueryMemSize", |p| {
        let n = p.a(0);
        p.ret(n * (104 + 2048))
    }),
    ("sceMpegRingbufferQueryPackNum", |p| {
        let n = p.a(0);
        p.ret(n / (104 + 2048))
    }),
    ("sceMpegRingbufferConstruct", mpeg_ring),
    ("sceMpegRingbufferDestruct", ok),
    ("sceMpegRingbufferAvailableSize", ring_free),
    ("sceMpegRingbufferPut", ring_put),
    ("sceMpegCreate", mpeg_create),
    ("sceMpegDelete", ok),
    ("sceMpegQueryStreamOffset", |p| {
        let (b, o) = (p.a(1), p.a(2));
        let v = p.mem.r32(b + 8).swap_bytes();
        p.mem.w32(o, v);
        p.ret(0)
    }),
    ("sceMpegQueryStreamSize", |p| {
        let (b, o) = (p.a(0), p.a(1));
        let v = p.mem.r32(b + 12).swap_bytes();
        p.mem.w32(o, v);
        p.ret(0)
    }),
    ("sceMpegRegistStream", |p| p.ret(1)),
    ("sceMpegUnRegistStream", ok),
    ("sceMpegMallocAvcEsBuf", |p| p.ret(1)),
    ("sceMpegFreeAvcEsBuf", ok),
    ("sceMpegInitAu", ok),
    ("sceMpegGetAvcAu", |p| mpeg_au(p, true)),
    ("sceMpegGetAtracAu", |p| mpeg_au(p, false)),
    ("sceMpegQueryAtracEsSize", |p| {
        let (a, b) = (p.a(1), p.a(2));
        p.mem.w32(a, 2112);
        p.mem.w32(b, 8192);
        p.ret(0)
    }),
    ("sceMpegAvcDecodeMode", ok),
    ("sceMpegAvcDecode", |p| {
        // Image non décodée : noire.
        let (w, buf, o) = (p.a(2), p.mem.r32(p.a(3)), p.a(4));
        if p.mem.valid(buf) {
            p.mem.slice(buf, w * 272 * 4).fill(0);
        }
        p.mem.w32(o, 1);
        p.ret(0);
        p.eat_us(3000)
    }),
    ("sceMpegAvcDecodeStop", |p| {
        let o = p.a(3);
        p.mem.w32(o, 0);
        p.ret(0)
    }),
    ("sceMpegAvcDecodeFlush", ok),
    ("sceMpegFlushAllStream", mpeg_flush),
    ("sceMpegAtracDecode", |p| {
        let o = p.a(2);
        p.mem.slice(o, 8192).fill(0);
        p.ret(0);
        p.eat_us(500)
    }),
    ("scePsmfPlayerCreate", |p| p.ret(0x8061_6001)),
];
