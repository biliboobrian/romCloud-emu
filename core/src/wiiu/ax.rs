//! sndcore2 (AX) : voix PCM et ADPCM, volumes, filtre, mélange TV et GamePad à 48 kHz par pas de 3 ms.
use super::mem::Mem;
use super::os::*;

pub const RATE: u32 = 48_000;
const VOICES: usize = 96;
/// Échantillons à 48 kHz par pas.
const STEP: usize = 144;
/// Taille de AXVoice.
const SIZE: u32 = 0x58;
const V_STATE: u32 = 4;
const V_OFFS: u32 = 0x34;

#[derive(Clone, Default)]
pub struct Voice {
    pub used: bool,
    pub priority: u32,
    callback: u32,
    callback_ex: u32,
    user: u32,
    pub playing: bool,
    format: u16,
    looped: bool,
    loop_at: u32,
    end: u32,
    pub cur: u32,
    data: u32,
    ratio: f64,
    frac: f64,
    src: u32,
    volume: i32,
    delta: i32,
    coefs: [i32; 16],
    pred: u32,
    hist: [i32; 2],
    loop_ctx: (u32, [i32; 2]),
    /// Volume et pas, par sortie (TV 6 canaux, GamePad 4).
    mix: [[(i32, i32); 6]; 2],
    lpf: Option<(i32, i32)>,
    lpf_y: i32,
    /// Échantillons entourant la position.
    last: [i32; 2],
    started: bool,
    ended: bool,
    loops: u32,
}

pub struct Ax {
    pub voices: Vec<Voice>,
    base: u32,
    pub on: bool,
    rate32: bool,
    callbacks: Vec<u32>,
    core: usize,
    volume: [i32; 2],
    pub out: Vec<i16>,
    next: u64,
    pub ticks: u64,
    pub played: u64,
}

impl Ax {
    pub fn new() -> Ax {
        Ax { voices: vec![Voice::default(); VOICES], base: 0, on: false, rate32: true, callbacks: Vec::new(), core: 1, volume: [0x8000; 2], out: Vec::new(), next: 0, ticks: 0, played: 0 }
    }
}

impl Voice {
    /// Échantillon suivant de la source ; faux : fin de la voix.
    fn fetch(&mut self, m: &Mem) -> bool {
        if self.ended {
            return false;
        }
        let s = match self.format {
            10 => m.r16(self.data.wrapping_add(2 * self.cur)) as i16 as i32,
            25 => (m.r8(self.data.wrapping_add(self.cur)) as i8 as i32) << 8,
            _ => {
                if self.cur & 15 == 0 {
                    self.pred = m.r8(self.data.wrapping_add(self.cur >> 1)) as u32;
                    self.cur += 2;
                }
                let b = m.r8(self.data.wrapping_add(self.cur >> 1));
                let n = if self.cur & 1 == 0 { b >> 4 } else { b & 15 } as i32;
                let n = if n >= 8 { n - 16 } else { n };
                let k = (self.pred >> 4 & 7) as usize;
                let v = ((n << (self.pred & 15)) << 11) + 1024 + self.coefs[2 * k] * self.hist[0] + self.coefs[2 * k + 1] * self.hist[1];
                let v = (v >> 11).clamp(-32768, 32767);
                self.hist = [v, self.hist[0]];
                v
            }
        };
        self.last = [self.last[1], s];
        let at_end = self.cur >= self.end;
        self.cur = self.cur.wrapping_add(1);
        if at_end {
            if !self.looped {
                self.ended = true;
                return true;
            }
            self.cur = self.loop_at;
            self.loops += 1;
            if self.format == 0 {
                self.pred = self.loop_ctx.0;
                self.hist = self.loop_ctx.1;
            }
        }
        true
    }

    fn render(&mut self, m: &Mem, rate32: bool, out: &mut [[i32; 2]; STEP], dev: usize, vol: i32) {
        let step = if self.src == 0 { 1.0 } else { self.ratio } * if rate32 { 2.0 / 3.0 } else { 1.0 };
        for o in out.iter_mut() {
            if !self.started {
                self.started = true;
                self.ended = false;
                self.last = [0, 0];
                self.frac = 0.0;
                if !self.fetch(m) {
                    self.playing = false;
                    return;
                }
                // Premier échantillon aux deux bornes : pas de fondu d'entrée.
                self.last[0] = self.last[1];
            }
            while self.frac >= 1.0 {
                self.frac -= 1.0;
                if !self.fetch(m) {
                    self.playing = false;
                    return;
                }
            }
            let f = (self.frac * 32768.0) as i32;
            let mut s = self.last[0] + (((self.last[1] - self.last[0]) * f) >> 15);
            self.frac += step;
            if let Some((a, b)) = self.lpf {
                s = ((s as i64 * a as i64 + self.lpf_y as i64 * b as i64) >> 15) as i32;
                self.lpf_y = s;
            }
            s = ((s as i64 * self.volume as i64) >> 15) as i32;
            self.volume = (self.volume + self.delta).clamp(0, 0xFFFF);
            let ch = &mut self.mix[dev];
            let g = |v: i32| ((s as i64 * v as i64) >> 15) as i32;
            // Arrière et centre repliés sur la stéréo.
            o[0] += ((g(ch[0].0) + (g(ch[2].0) + g(ch[4].0)) * 181 / 256) as i64 * vol as i64 >> 15) as i32;
            o[1] += ((g(ch[1].0) + (g(ch[3].0) + g(ch[4].0)) * 181 / 256) as i64 * vol as i64 >> 15) as i32;
            for d in &mut self.mix {
                for c in d.iter_mut() {
                    c.0 = (c.0 + c.1).clamp(0, 0xFFFF);
                }
            }
        }
    }
}

/// Un pas de 3 ms : mélange, puis rappels du programme (qui préparent le pas suivant).
pub fn tick(os: &mut Os, at: u64) {
    if !os.ax.on {
        return;
    }
    os.ax.ticks += 1;
    os.ax.next = at + CLOCK * 3 / 1000;
    let n = os.ax.next;
    os.push_event(n, Event::Ax);
    let mut buf = [[0i32; 2]; STEP];
    let dev = (os.io.view == 1) as usize;
    let vol = os.ax.volume[dev];
    let r32 = os.ax.rate32;
    for i in 0..VOICES {
        if !os.ax.voices[i].used || !os.ax.voices[i].playing {
            continue;
        }
        os.ax.played += 1;
        let v = &mut os.ax.voices[i];
        v.render(&os.mem, r32, &mut buf, dev, vol);
        let (cur, playing) = (v.cur, v.playing);
        let a = os.ax.base + SIZE * i as u32;
        os.mem.w32(a + V_OFFS + 12, cur);
        os.mem.w32(a + V_STATE, playing as u32);
    }
    for s in buf {
        os.ax.out.push(s[0].clamp(-32768, 32767) as i16);
        os.ax.out.push(s[1].clamp(-32768, 32767) as i16);
    }
    let k = os.ax.core;
    // Un rappel qui n'a pas fini n'est pas empilé une seconde fois.
    if os.services[k].len() < 16 {
        for f in os.ax.callbacks.clone() {
            os.service(k, f, [0; 4]);
        }
    }
}

fn start(os: &mut Os, rate32: bool) {
    if os.ax.base == 0 {
        os.ax.base = os.sys_alloc(SIZE * VOICES as u32, 64);
    }
    for i in 0..VOICES as u32 {
        let a = os.ax.base + SIZE * i;
        os.mem.fill(a, 0, SIZE);
        os.mem.w32(a, i);
    }
    os.ax.voices = vec![Voice::default(); VOICES];
    os.ax.rate32 = rate32;
    os.ax.callbacks.clear();
    os.ax.core = os.core;
    if !os.ax.on {
        os.ax.on = true;
        let at = os.now() + CLOCK * 3 / 1000;
        os.push_event(at, Event::Ax);
    }
}

/// Voix désignée par un argument.
fn vi(os: &Os, k: usize) -> Option<usize> {
    let i = os.a(k).wrapping_sub(os.ax.base) / SIZE;
    ((i as usize) < VOICES && os.ax.base != 0).then_some(i as usize)
}
fn with(os: &mut Os, f: impl FnOnce(&mut Os, usize, u32)) {
    if let Some(i) = vi(os, 0) {
        let a = os.ax.base + SIZE * i as u32;
        f(os, i, a)
    }
}
fn acquire(os: &mut Os, ex: bool) {
    let (p, cb, user) = (os.a(0), os.a(1), os.a(2));
    if !os.ax.on || p == 0 {
        return os.ret(0);
    }
    let i = match os.ax.voices.iter().position(|v| !v.used) {
        Some(i) => i,
        None => {
            // Voix la moins prioritaire prise à son propriétaire, qui en est prévenu.
            let Some((i, v)) = os.ax.voices.iter().enumerate().filter(|(_, v)| v.priority < p).min_by_key(|(_, v)| v.priority) else { return os.ret(0) };
            let (c, e, u, k) = (v.callback, v.callback_ex, v.user, os.core);
            if c != 0 {
                os.service(k, c, [u, 0, 0, 0]);
            } else {
                os.service(k, e, [u, 0, 0, 0]);
            }
            i
        }
    };
    let mut v = Voice { used: true, priority: p, user, ratio: 1.0, src: 1, volume: 0x8000, ..Voice::default() };
    if ex {
        v.callback_ex = cb;
    } else {
        v.callback = cb;
    }
    os.ax.voices[i] = v;
    let a = os.ax.base + SIZE * i as u32;
    os.mem.fill(a, 0, SIZE);
    os.mem.w32(a, i as u32);
    os.mem.w32(a + 0x1C, p);
    os.mem.w32(a + 0x20, cb);
    os.mem.w32(a + 0x24, user);
    os.ret(a)
}
fn put_offsets(os: &Os, i: usize, p: u32) {
    let v = &os.ax.voices[i];
    os.mem.w16(p, v.format);
    os.mem.w16(p + 2, v.looped as u16);
    for (k, x) in [v.loop_at, v.end, v.cur, v.data].into_iter().enumerate() {
        os.mem.w32(p + 4 + 4 * k as u32, x);
    }
}
fn set_offsets(os: &mut Os) {
    let p = os.a(1);
    with(os, |os, i, a| {
        let m = &os.mem;
        let (f, l, lo, end, cur, data) = (m.r16(p), m.r16(p + 2) != 0, m.r32(p + 4), m.r32(p + 8), m.r32(p + 12), m.r32(p + 16));
        let v = &mut os.ax.voices[i];
        (v.format, v.looped, v.loop_at, v.end, v.cur, v.data) = (f, l, lo, end, cur, data);
        v.started = false;
        v.ended = false;
        put_offsets(os, i, a + V_OFFS);
    })
}
/// Position donnée par rapport à une autre adresse de données.
fn rebase(v: &Voice, off: u32, samples: u32) -> u32 {
    let d = samples.wrapping_sub(v.data);
    off.wrapping_add(match v.format {
        10 => d / 2,
        25 => d,
        _ => d.wrapping_mul(2),
    })
}

const ZERO: Hle = |os| os.ret(0);
const NOP: Hle = |_| {};

/// Les mêmes fonctions existent dans sndcore2 (programmes récents) et snd_core (anciens).
macro_rules! ax {
    ($($n:literal => $f:expr,)*) => {
        &[$(("sndcore2", $n, $f), ("snd_core", $n, $f),)*
          ("snduser2", "AXFXReverbHiInit", ZERO), ("snduser2", "MIXInit", NOP), ("snduser2", "MIXUpdateSettings", NOP), ("snduser2", "SPInitSoundTable", NOP)]
    };
}
pub const TABLE: &[(&str, &str, Hle)] = ax! {
    "AXInit" => |os| start(os, true),
    "AXInitEx" => |os| start(os, true),
    "AXInitWithParams" => |os| {
        let r = os.mem.r32(os.a(0));
        start(os, r == 0)
    },
    "AXQuit" => |os| os.ax.on = false,
    "AXIsInit" => |os| {
        let v = os.ax.on;
        os.ret(v as u32)
    },
    "AXGetInputSamplesPerFrame" => |os| {
        let v = os.ax.rate32;
        os.ret(if v { 96 } else { 144 })
    },
    "AXGetInputSamplesPerSec" => |os| {
        let v = os.ax.rate32;
        os.ret(if v { 32000 } else { 48000 })
    },
    "AXGetRendererFreq" => |os| {
        let v = os.ax.rate32;
        os.ret(if v { 32000 } else { 48000 })
    },
    "AXGetMaxVoices" => |os| os.ret(VOICES as u32),
    "AXSetMaxVoices" => ZERO,
    "AXRegisterAppFrameCallback" => |os| {
        let f = os.a(0);
        if f != 0 && !os.ax.callbacks.contains(&f) {
            os.ax.callbacks.push(f);
        }
        os.ax.core = os.core;
        os.ret(0)
    },
    "AXDeregisterAppFrameCallback" => |os| {
        let f = os.a(0);
        os.ax.callbacks.retain(|&x| x != f);
        os.ret(0)
    },
    "AXRegisterFrameCallback" => |os| {
        let f = os.a(0);
        let old = os.ax.callbacks.first().copied().unwrap_or(0);
        os.ax.callbacks.clear();
        if f != 0 {
            os.ax.callbacks.push(f);
        }
        os.ax.core = os.core;
        os.ret(old)
    },
    "AXRegisterCallback" => |os| {
        let f = os.a(0);
        let old = os.ax.callbacks.first().copied().unwrap_or(0);
        os.ax.callbacks.clear();
        if f != 0 {
            os.ax.callbacks.push(f);
        }
        os.ret(old)
    },
    "AXAcquireVoice" => |os| acquire(os, false),
    "AXAcquireVoiceEx" => |os| acquire(os, true),
    "AXFreeVoice" => |os| with(os, |os, i, a| {
        os.ax.voices[i] = Voice::default();
        os.mem.w32(a + V_STATE, 0);
        os.mem.w32(a + 0x1C, 0)
    }),
    "AXVoiceBegin" => ZERO,
    "AXVoiceEnd" => ZERO,
    "AXUserBegin" => ZERO,
    "AXUserEnd" => ZERO,
    "AXVoiceIsProtected" => ZERO,
    "AXIsVoiceRunning" => |os| {
        let v = vi(os, 0).is_some_and(|i| os.ax.voices[i].playing);
        os.ret(v as u32)
    },
    "AXSetVoiceState" => |os| {
        let s = os.a(1);
        with(os, |os, i, a| {
            os.ax.voices[i].playing = s == 1;
            os.ax.voices[i].ended = false;
            os.mem.w32(a + V_STATE, s)
        })
    },
    "AXSetVoiceType" => NOP,
    "AXSetVoicePriority" => |os| {
        let p = os.a(1);
        with(os, |os, i, _| os.ax.voices[i].priority = p)
    },
    "AXSetVoiceVe" => |os| {
        let p = os.a(1);
        with(os, |os, i, _| {
            os.ax.voices[i].volume = os.mem.r16(p) as i32;
            os.ax.voices[i].delta = os.mem.r16(p + 2) as i16 as i32
        })
    },
    "AXSetVoiceVeDelta" => |os| {
        let d = os.a(1) as i16 as i32;
        with(os, |os, i, _| os.ax.voices[i].delta = d)
    },
    "AXSetVoiceDeviceMix" => |os| {
        let (ty, id, p) = (os.a(1), os.a(2), os.a(3));
        with(os, |os, i, _| {
            if ty < 2 && id == 0 {
                let n = if ty == 0 { 6 } else { 4 };
                for c in 0..n {
                    let a = p + 16 * c as u32;
                    os.ax.voices[i].mix[ty as usize][c] = (os.mem.r16(a) as i32, os.mem.r16(a + 2) as i16 as i32);
                }
            }
        });
        os.ret(0)
    },
    // Ancienne forme : gauche, pas, droite, pas, arrière gauche, pas, arrière droit, pas.
    "AXSetVoiceMix" => |os| {
        let p = os.a(1);
        with(os, |os, i, _| {
            let g = |k: u32| (os.mem.r16(p + 4 * k) as i32, os.mem.r16(p + 4 * k + 2) as i16 as i32);
            for d in 0..2 {
                os.ax.voices[i].mix[d][0] = g(0);
                os.ax.voices[i].mix[d][1] = g(1);
            }
        })
    },
    "AXSetVoiceOffsets" => set_offsets,
    "AXGetVoiceOffsets" => |os| {
        let p = os.a(1);
        with(os, |os, i, _| put_offsets(os, i, p))
    },
    "AXSetVoiceCurrentOffset" => |os| {
        let v = os.a(1);
        with(os, |os, i, a| {
            os.ax.voices[i].cur = v;
            os.mem.w32(a + V_OFFS + 12, v)
        })
    },
    "AXSetVoiceCurrentOffsetEx" => |os| {
        let (v, s) = (os.a(1), os.a(2));
        with(os, |os, i, _| os.ax.voices[i].cur = rebase(&os.ax.voices[i], v, s))
    },
    "AXGetVoiceCurrentOffsetEx" => |os| {
        let s = os.a(1);
        let r = vi(os, 0).map_or(0, |i| {
            let v = &os.ax.voices[i];
            v.cur.wrapping_sub(rebase(v, 0, s))
        });
        os.ret(r)
    },
    "AXSetVoiceLoopOffset" => |os| {
        let v = os.a(1);
        with(os, |os, i, a| {
            os.ax.voices[i].loop_at = v;
            os.mem.w32(a + V_OFFS + 4, v)
        })
    },
    "AXSetVoiceLoopOffsetEx" => |os| {
        let (v, s) = (os.a(1), os.a(2));
        with(os, |os, i, _| os.ax.voices[i].loop_at = rebase(&os.ax.voices[i], v, s))
    },
    "AXSetVoiceEndOffset" => |os| {
        let v = os.a(1);
        with(os, |os, i, a| {
            os.ax.voices[i].end = v;
            os.mem.w32(a + V_OFFS + 8, v)
        })
    },
    "AXSetVoiceEndOffsetEx" => |os| {
        let (v, s) = (os.a(1), os.a(2));
        with(os, |os, i, _| os.ax.voices[i].end = rebase(&os.ax.voices[i], v, s))
    },
    "AXSetVoiceLoop" => |os| {
        let v = os.a(1) != 0;
        with(os, |os, i, a| {
            os.ax.voices[i].looped = v;
            os.mem.w16(a + V_OFFS + 2, v as u16)
        })
    },
    "AXGetVoiceLoopCount" => |os| {
        let r = vi(os, 0).map_or(0, |i| os.ax.voices[i].loops);
        os.ret(r)
    },
    "AXSetVoiceSrcType" => |os| {
        let v = os.a(1);
        with(os, |os, i, _| os.ax.voices[i].src = v)
    },
    "AXSetVoiceSrcRatio" => |os| {
        let r = os.f(0);
        with(os, |os, i, _| os.ax.voices[i].ratio = r.max(0.0) as f64);
        os.ret(if r < 0.0 { u32::MAX } else { 0 })
    },
    "AXSetVoiceSrc" => |os| {
        let p = os.a(1);
        with(os, |os, i, _| os.ax.voices[i].ratio = os.mem.r32(p) as f64 / 65536.0)
    },
    "AXSetVoiceAdpcm" => |os| {
        let p = os.a(1);
        with(os, |os, i, _| {
            let g = |k: u32| os.mem.r16(p + 2 * k) as i16 as i32;
            let v = &mut os.ax.voices[i];
            for k in 0..16 {
                v.coefs[k as usize] = g(k);
            }
            v.pred = g(17) as u32 & 0xFF;
            v.hist = [g(18), g(19)]
        })
    },
    "AXSetVoiceAdpcmLoop" => |os| {
        let p = os.a(1);
        with(os, |os, i, _| {
            let g = |k: u32| os.mem.r16(p + 2 * k) as i16 as i32;
            os.ax.voices[i].loop_ctx = (g(0) as u32 & 0xFF, [g(1), g(2)])
        })
    },
    "AXSetVoiceLpf" => |os| {
        let p = os.a(1);
        with(os, |os, i, _| {
            let g = |k: u32| os.mem.r16(p + 2 * k) as i16 as i32;
            let v = &mut os.ax.voices[i];
            v.lpf = (g(0) != 0).then(|| (g(2) as u16 as i32, g(3) as u16 as i32));
            v.lpf_y = g(1)
        })
    },
    "AXSetVoiceLpfCoefs" => |os| {
        let (a, b) = (os.a(1) & 0xFFFF, os.a(2) & 0xFFFF);
        with(os, |os, i, _| if os.ax.voices[i].lpf.is_some() { os.ax.voices[i].lpf = Some((a as i32, b as i32)) })
    },
    // Passe-bas du premier ordre de coupure f : y = a0 x + b0 y1.
    "AXComputeLpfCoefs" => |os| {
        let (f, pa, pb) = (os.a(0), os.a(1), os.a(2));
        let rate = if os.ax.rate32 { 32000.0 } else { 48000.0 };
        let c = 2.0 - (2.0 * std::f64::consts::PI * f as f64 / rate).cos();
        let b = c - (c * c - 1.0).sqrt();
        let b0 = (b * 32768.0).clamp(0.0, 32767.0) as u32;
        os.mem.w16(pa, (32767 - b0) as u16);
        os.mem.w16(pb, b0 as u16)
    },
    "AXSetVoiceBiquad" => NOP,
    "AXSetVoiceInitialTimeDelay" => ZERO,
    "AXSetVoiceItdOn" => NOP,
    "AXSetVoiceItdTarget" => NOP,
    "AXSetVoiceRmtOn" => NOP,
    "AXSetVoiceRmtIIRCoefs" => NOP,
    "AXSetMasterVolume" => |os| os.ax.volume[0] = (os.a(0) & 0xFFFF) as i32,
    "AXSetMasterDRCVolume" => |os| os.ax.volume[1] = (os.a(0) & 0xFFFF) as i32,
    "AXSetDeviceVolume" => |os| {
        let (t, v) = (os.a(0), os.a(2) & 0xFFFF);
        if t < 2 {
            os.ax.volume[t as usize] = v as i32;
        }
        os.ret(0)
    },
    "AXGetDeviceVolume" => |os| {
        let t = os.a(0);
        let v = os.ax.volume.get(t as usize).copied().unwrap_or(0x8000);
        os.mem.w16(os.a(2), v as u16);
        os.ret(0)
    },
    "AXSetDefaultMixerSelect" => ZERO,
    "AXSetDeviceMode" => ZERO,
    "AXGetDeviceMode" => |os| {
        os.mem.w32(os.a(1), 0);
        os.ret(0)
    },
    "AXSetMode" => ZERO,
    "AXGetMode" => ZERO,
    "AXSetDeviceUpsampleStage" => ZERO,
    "AXSetDeviceLinearUpsampler" => ZERO,
    "AXSetDeviceCompressor" => ZERO,
    "AXRegisterDeviceFinalMixCallback" => ZERO,
    "AXRegisterAuxCallback" => ZERO,
    "AXSetAuxReturnVolume" => ZERO,
    "AXSetDRCVSMode" => ZERO,
    "AXInitProfile" => NOP,
    "AXGetSwapProfile" => ZERO,
    "AXGetNumVoices" => |os| {
        let n = os.ax.voices.iter().filter(|v| v.used).count();
        os.ret(n as u32)
    },
};

#[cfg(test)]
mod tests {
    use super::*;
    /// PCM 16 bits à la vitesse du mélange, boucle et fin ; ADPCM à coefficients nuls (paliers connus).
    #[test]
    fn voix() {
        let m = Mem::new();
        let a = super::super::mem::MEM2;
        for i in 0..64 {
            m.w16(a + 2 * i, (i * 100) as u16);
        }
        let full = |v: &mut Voice| {
            v.mix[0][0] = (0x8000, 0);
            v.volume = 0x8000;
        };
        let mut v = Voice { used: true, playing: true, format: 10, end: 31, data: a, src: 0, ..Voice::default() };
        full(&mut v);
        let mut o = [[0; 2]; STEP];
        v.render(&m, false, &mut o, 0, 0x8000);
        assert!(!v.playing);
        assert_eq!((o[0][0], o[1][0], o[2][0], o[31][0], o[40][0], o[5][1]), (0, 0, 100, 3000, 0, 0));
        let mut v = Voice { used: true, playing: true, format: 10, end: 31, loop_at: 16, looped: true, data: a, src: 1, ratio: 2.0, ..Voice::default() };
        full(&mut v);
        let mut o = [[0; 2]; STEP];
        v.render(&m, false, &mut o, 0, 0x8000);
        assert!(v.playing && v.loops > 10);
        assert_eq!((o[1][0], o[2][0], o[15][0]), (100, 300, 2900));
        // ADPCM : échelle 2^4, coefficients nuls → quartet × 16.
        m.put(a, &[0x04, 0x12, 0x7F, 0x80, 0, 0, 0, 0]);
        let mut v = Voice { used: true, playing: true, format: 0, end: 15, cur: 0, data: a, src: 0, ..Voice::default() };
        full(&mut v);
        let mut o = [[0; 2]; STEP];
        v.render(&m, false, &mut o, 0, 0x8000);
        assert_eq!([o[1][0], o[2][0], o[3][0], o[4][0], o[5][0], o[6][0]], [16, 32, 112, -16, -128, 0]);
    }
}
