//! Son : voies PCM mélangées à 44,1 kHz.
use super::thread::W;
use super::*;

pub const NOT_INIT: u32 = 0x8026_0001;
pub const BUSY: u32 = 0x8026_0002;
pub const INVALID_CH: u32 = 0x8026_0003;
pub const NO_CHANNELS: u32 = 0x8026_0005;
pub const BAD_SIZE: u32 = 0x8026_0006;
pub const BAD_FORMAT: u32 = 0x8026_0007;
pub const NOT_RESERVED: u32 = 0x8026_0008;
pub const BAD_FREQ: u32 = 0x8026_000A;
pub const BAD_VOLUME: u32 = 0x8026_000B;
pub const ALREADY: u32 = 0x8026_8002;

/// Voie 8 : sortie unique (Output2, SRC).
pub const SRC: usize = 8;

#[derive(Default)]
pub struct Channel {
    pub reserved: bool,
    pub samples: u32,
    pub mono: bool,
    pub vol: (u32, u32),
    pub queue: std::collections::VecDeque<i16>,
    pub freq: u32,
}

pub struct Audio {
    pub ch: Vec<Channel>,
}
impl Audio {
    pub fn new() -> Audio {
        Audio { ch: (0..9).map(|_| Channel::default()).collect() }
    }
}

impl Psp {
    /// Mélange 64 échantillons et réveille ce qui attend.
    pub fn audio_tick(&mut self) {
        let mut mix = [0i32; 128];
        for (i, c) in self.k.audio.ch.iter_mut().enumerate() {
            let _ = i;
            let n = c.queue.len().min(128);
            for (m, s) in mix.iter_mut().zip(c.queue.drain(..n)) {
                *m += s as i32;
            }
        }
        if self.audio.len() < 44100 * 2 {
            self.audio.extend(mix.iter().map(|&s| s.clamp(-32768, 32767) as i16));
        }
        for i in 0..9u32 {
            let left = (self.k.audio.ch[i as usize].queue.len() / 2) as u32;
            for th in self.waiters(W::Audio, i, false) {
                let w = &self.thread(th).unwrap().wait;
                // d[1] : échantillons qui peuvent rester dans la file.
                if left <= w.d[1] {
                    let v = w.d[0];
                    self.wake(th, v);
                }
            }
        }
    }

    /// Ajoute un tampon à la file de la voie.
    fn audio_push(&mut self, i: usize, addr: u32, l: u32, r: u32) {
        let mem = self.mem;
        let c = &mut self.k.audio.ch[i];
        let n = c.samples as usize;
        let (l, r) = (l as i32, r as i32);
        let get = |k: usize| -> (i32, i32) {
            if c.mono {
                let s = mem.r16(addr.wrapping_add(2 * k as u32)) as i16 as i32;
                (s, s)
            } else {
                let a = addr.wrapping_add(4 * k as u32);
                (mem.r16(a) as i16 as i32, mem.r16(a.wrapping_add(2)) as i16 as i32)
            }
        };
        let put = |q: &mut std::collections::VecDeque<i16>, (a, b): (i32, i32)| {
            q.push_back(((a * l) >> 15).clamp(-32768, 32767) as i16);
            q.push_back(((b * r) >> 15).clamp(-32768, 32767) as i16);
        };
        if i == SRC && c.freq != 0 && c.freq != 44100 {
            // Autre fréquence : interpolation linéaire.
            let m = n * 44100 / c.freq as usize;
            let mut tmp = Vec::with_capacity(m);
            for k in 0..m {
                let p = k as u64 * c.freq as u64 * 256 / 44100;
                let (j, f) = ((p >> 8) as usize, (p & 255) as i32);
                let (a, b) = (get(j.min(n - 1)), get((j + 1).min(n - 1)));
                tmp.push(((a.0 * (256 - f) + b.0 * f) >> 8, (a.1 * (256 - f) + b.1 * f) >> 8));
            }
            for s in tmp {
                put(&mut c.queue, s);
            }
        } else {
            for k in 0..n {
                let s = get(k);
                put(&mut c.queue, s);
            }
        }
    }

    fn audio_out(&mut self, i: usize, l: u32, r: u32, addr: u32, block: bool) {
        let busy = !self.k.audio.ch[i].queue.is_empty();
        let n = self.k.audio.ch[i].samples;
        let left = (self.k.audio.ch[i].queue.len() / 2) as u32;
        let _ = left;
        if busy && !block {
            return self.ret(BUSY);
        }
        if addr != 0 {
            self.audio_push(i, addr, l, r);
        }
        let v = if addr == 0 && !busy { 0 } else { n };
        self.ret(v);
        if busy && block && self.can_wait() {
            // Attente de la fin des tampons précédents.
            let keep = if addr != 0 { (self.k.audio.ch[i].queue.len() / 2) as u32 - left } else { 0 };
            self.wait(W::Audio, i as u32, [v, keep, 0, 0], 0, false);
        }
    }
}

fn chan(p: &mut Psp, i: u32) -> Result<usize, u32> {
    if i >= 8 {
        return Err(INVALID_CH);
    }
    if !p.k.audio.ch[i as usize].reserved {
        return Err(NOT_RESERVED);
    }
    Ok(i as usize)
}
fn reserve(p: &mut Psp) {
    let (ch, n, fmt) = (p.a(0) as i32, p.a(1), p.a(2));
    let i = if ch < 0 {
        match (0..8).rev().find(|&i| !p.k.audio.ch[i].reserved) {
            Some(i) => i,
            None => return p.ret(NO_CHANNELS),
        }
    } else {
        ch as usize
    };
    if i >= 8 {
        return p.ret(INVALID_CH);
    }
    if n & 63 != 0 || n == 0 || n > 0xFFC0 {
        return p.ret(BAD_SIZE);
    }
    if fmt != 0 && fmt != 0x10 {
        return p.ret(BAD_FORMAT);
    }
    if p.k.audio.ch[i].reserved {
        return p.ret(INVALID_CH);
    }
    let c = &mut p.k.audio.ch[i];
    c.reserved = true;
    c.samples = n;
    c.mono = fmt == 0x10;
    c.vol = (0, 0);
    p.ret(i as u32);
}
fn release(p: &mut Psp) {
    let i = p.a(0);
    match chan(p, i) {
        Ok(i) => {
            let c = &mut p.k.audio.ch[i];
            c.reserved = false;
            c.queue.clear();
            p.ret(0);
        }
        Err(e) => p.ret(e),
    }
}
fn output(p: &mut Psp, panned: bool, block: bool) {
    let (i, l) = (p.a(0), p.a(1));
    let (r, buf) = if panned { (p.a(2), p.a(3)) } else { (l, p.a(2)) };
    if l > 0xFFFF || r > 0xFFFF {
        return p.ret(BAD_VOLUME);
    }
    match chan(p, i) {
        Ok(i) => {
            p.k.audio.ch[i].vol = (l, r);
            p.audio_out(i, l, r, buf, block);
        }
        Err(e) => p.ret(e),
    }
}
fn rest_len(p: &mut Psp) {
    let i = p.a(0);
    match chan(p, i) {
        Ok(i) => {
            let n = (p.k.audio.ch[i].queue.len() / 2) as u32;
            p.ret(n);
        }
        Err(e) => p.ret(e),
    }
}
fn set_len(p: &mut Psp) {
    let (i, n) = (p.a(0), p.a(1));
    match chan(p, i) {
        Ok(_) if n & 63 != 0 || n == 0 || n > 0xFFC0 => p.ret(BAD_SIZE),
        Ok(i) => {
            p.k.audio.ch[i].samples = n;
            p.ret(0);
        }
        Err(e) => p.ret(e),
    }
}
fn set_config(p: &mut Psp) {
    let (i, f) = (p.a(0), p.a(1));
    match chan(p, i) {
        Ok(_) if f != 0 && f != 0x10 => p.ret(BAD_FORMAT),
        Ok(i) => {
            p.k.audio.ch[i].mono = f == 0x10;
            p.ret(0);
        }
        Err(e) => p.ret(e),
    }
}
fn set_volume(p: &mut Psp) {
    let (i, l, r) = (p.a(0), p.a(1), p.a(2));
    match chan(p, i) {
        Ok(_) if l > 0xFFFF || r > 0xFFFF => p.ret(BAD_VOLUME),
        Ok(i) => {
            p.k.audio.ch[i].vol = (l, r);
            p.ret(0);
        }
        Err(e) => p.ret(e),
    }
}
fn out2_reserve(p: &mut Psp, n: u32, freq: u32) {
    if !(17..=4111).contains(&n) {
        return p.ret(BAD_SIZE);
    }
    if !matches!(freq, 0 | 8000 | 11025 | 12000 | 16000 | 22050 | 24000 | 32000 | 44100 | 48000) {
        return p.ret(BAD_FREQ);
    }
    let c = &mut p.k.audio.ch[SRC];
    if c.reserved {
        return p.ret(ALREADY);
    }
    c.reserved = true;
    c.samples = n;
    c.mono = false;
    c.freq = freq;
    p.ret(0);
}
fn out2_output(p: &mut Psp) {
    let (v, buf) = (p.a(0), p.a(1));
    if v > 0xFFFFF {
        return p.ret(BAD_VOLUME);
    }
    if !p.k.audio.ch[SRC].reserved {
        return p.ret(NOT_RESERVED);
    }
    p.audio_out(SRC, v & 0xFFFF, v & 0xFFFF, buf, true);
}
fn out2_release(p: &mut Psp) {
    let c = &mut p.k.audio.ch[SRC];
    if !c.reserved {
        return p.ret(NOT_RESERVED);
    }
    if !c.queue.is_empty() {
        return p.ret(ALREADY);
    }
    c.reserved = false;
    p.ret(0);
}
fn out2_length(p: &mut Psp) {
    let n = p.a(0);
    let c = &mut p.k.audio.ch[SRC];
    if !c.reserved {
        return p.ret(NOT_RESERVED);
    }
    if !(17..=4111).contains(&n) {
        return p.ret(BAD_SIZE);
    }
    c.samples = n;
    p.ret(0);
}
fn out2_rest(p: &mut Psp) {
    let c = &p.k.audio.ch[SRC];
    let v = if c.reserved { (c.queue.len() / 2) as u32 } else { NOT_RESERVED };
    p.ret(v);
}
fn ok(p: &mut Psp) {
    p.ret(0);
}

pub const TABLE: &[(&str, F)] = &[
    ("sceAudioChReserve", reserve),
    ("sceAudioChRelease", release),
    ("sceAudioOutput", |p| output(p, false, false)),
    ("sceAudioOutputBlocking", |p| output(p, false, true)),
    ("sceAudioOutputPanned", |p| output(p, true, false)),
    ("sceAudioOutputPannedBlocking", |p| output(p, true, true)),
    ("sceAudioGetChannelRestLen", rest_len),
    ("sceAudioGetChannelRestLength", rest_len),
    ("sceAudioSetChannelDataLen", set_len),
    ("sceAudioChangeChannelConfig", set_config),
    ("sceAudioChangeChannelVolume", set_volume),
    ("sceAudioOutput2Reserve", |p| {
        let n = p.a(0);
        out2_reserve(p, n, 44100)
    }),
    ("sceAudioOutput2OutputBlocking", out2_output),
    ("sceAudioOutput2Release", out2_release),
    ("sceAudioOutput2ChangeLength", out2_length),
    ("sceAudioOutput2GetRestSample", out2_rest),
    ("sceAudioSRCChReserve", |p| {
        let (n, f, c) = (p.a(0), p.a(1), p.a(2));
        if c != 2 {
            return p.ret(if c == 4 { 0x8000_0003 } else { 0x8000_0104 });
        }
        out2_reserve(p, n, f)
    }),
    ("sceAudioSRCChRelease", out2_release),
    ("sceAudioSRCOutputBlocking", out2_output),
    ("sceAudioSetFrequency", ok),
    ("sceAudioInit", ok),
    ("sceAudioEnd", ok),
    ("sceAudioRoutingSetMode", ok),
    ("sceAudioRoutingGetMode", ok),
    ("sceAudioRoutingSetVolumeMode", ok),
    ("sceAudioRoutingGetVolumeMode", ok),
    ("sceVaudioChReserve", |p| {
        let (n, f) = (p.a(0), p.a(1));
        out2_reserve(p, n, f)
    }),
    ("sceVaudioChRelease", out2_release),
    ("sceVaudioOutputBlocking", out2_output),
    ("sceVaudioSetEffectType", ok),
    ("sceVaudioSetAlcMode", ok),
];
