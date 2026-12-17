//! Lecteur de CD : registres, commandes, réponses et interruptions, lecture des secteurs, son (CD-DA, XA).
use std::collections::VecDeque;

use super::disc::{bcd, bcd_msf, unbcd, Disc, SECTOR};
use super::gauss::ZIGZAG;

const NEVER: u64 = u64::MAX;
/// Cycles d'un secteur à vitesse simple.
const SECTOR_1X: u64 = 33_868_800 / 75;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Drive {
    Idle,
    /// Déplacement, puis : 0 rien, 1 lecture, 2 son.
    Seek(u8),
    Read,
    Play,
}

pub struct Cdrom {
    pub disc: Option<Disc>,
    region: char,
    index: u8,
    params: Vec<u8>,
    resp: VecDeque<u8>,
    int_enable: u8,
    int_flag: u8,
    pub irq: bool,
    /// Commande reçue, et instant de sa réponse.
    cmd: Option<u8>,
    t_cmd: u64,
    /// Deuxième réponse (commande) et son instant.
    second: Option<u8>,
    t_second: u64,
    t_sector: u64,
    t_deliver: u64,
    queue: VecDeque<(u8, Vec<u8>)>,
    /// INT1 en attente d'acquittement du précédent, avec son secteur.
    pending: Option<(Vec<u8>, Box<[u8; SECTOR]>)>,
    ready: Box<[u8; SECTOR]>,
    fifo: Vec<u8>,
    fifo_at: usize,
    mode: u8,
    stat_motor: bool,
    shell_opened: bool,
    /// Lecteur ouvert (changement de disque).
    shell_open: bool,
    drive: Drive,
    loc: i32,
    loc_set: bool,
    /// Prochain secteur lu.
    pos: i32,
    last: [u8; 8],
    header_ok: bool,
    filter: (u8, u8),
    mute: bool,
    vol: [u8; 4],
    vol_next: [u8; 4],
    xa_mute: bool,
    play_track: usize,
    // Son.
    audio: VecDeque<(i16, i16)>,
    xa_hist: [[i32; 2]; 2],
    xa_ring: [[i16; 32]; 2],
    xa_p: usize,
    xa_six: u32,
    pub sectors: u64,
}

impl Cdrom {
    pub fn new(mut disc: Option<Disc>) -> Cdrom {
        let region = disc.as_mut().map(|d| d.region()).unwrap_or(' ');
        Cdrom {
            disc,
            region,
            index: 0,
            params: Vec::new(),
            resp: VecDeque::new(),
            int_enable: 0,
            int_flag: 0,
            irq: false,
            cmd: None,
            t_cmd: NEVER,
            second: None,
            t_second: NEVER,
            t_sector: NEVER,
            t_deliver: NEVER,
            queue: VecDeque::new(),
            pending: None,
            ready: Box::new([0; SECTOR]),
            fifo: Vec::new(),
            fifo_at: 0,
            mode: 0x20,
            stat_motor: true,
            shell_opened: false,
            shell_open: false,
            drive: Drive::Idle,
            loc: 0,
            loc_set: false,
            pos: 0,
            last: [0; 8],
            header_ok: false,
            filter: (0, 0),
            mute: false,
            vol: [0x80, 0, 0, 0x80],
            vol_next: [0x80, 0, 0, 0x80],
            xa_mute: false,
            play_track: 0,
            audio: VecDeque::new(),
            xa_hist: [[0; 2]; 2],
            xa_ring: [[0; 32]; 2],
            xa_p: 0,
            xa_six: 6,
            sectors: 0,
        }
    }

    pub fn state(&self) -> String {
        format!("CD {:?} pos {} mode {:X} int {}/{:X} file {} attente {} commande {:?}", self.drive, self.pos, self.mode, self.int_flag, self.int_enable, self.queue.len(), self.pending.is_some(), self.cmd)
    }

    pub fn next_event(&self) -> u64 {
        self.t_cmd.min(self.t_second).min(self.t_sector).min(self.t_deliver)
    }

    /// Ouvre le lecteur (None) ou y pose un disque.
    pub fn set_disc(&mut self, disc: Option<Disc>) {
        self.shell_open = disc.is_none();
        if disc.is_none() {
            self.shell_opened = true;
            self.drive = Drive::Idle;
            self.t_sector = NEVER;
            self.stat_motor = false;
        } else {
            self.stat_motor = true;
        }
        if let Some(mut d) = disc {
            self.region = d.region();
            self.disc = Some(d);
        }
    }

    fn stat(&self) -> u8 {
        let mut s = 0;
        if self.stat_motor {
            s |= 2;
        }
        if self.shell_opened {
            s |= 0x10;
        }
        s | match self.drive {
            Drive::Idle => 0,
            Drive::Seek(_) => 0x40,
            Drive::Read => 0x20,
            Drive::Play => 0x80,
        }
    }

    pub fn read(&mut self, reg: u32) -> u8 {
        match reg & 3 {
            0 => {
                let mut s = self.index;
                s |= (self.params.is_empty() as u8) << 3;
                s |= ((self.params.len() < 16) as u8) << 4;
                s |= (!self.resp.is_empty() as u8) << 5;
                s |= ((self.fifo_at < self.fifo.len()) as u8) << 6;
                s |= (self.cmd.is_some() as u8) << 7;
                s | (!self.audio.is_empty() as u8) << 2
            }
            1 => self.resp.pop_front().unwrap_or(0),
            2 => self.data(),
            _ => {
                if self.index & 1 == 0 {
                    self.int_enable | 0xE0
                } else {
                    self.int_flag | 0xE0
                }
            }
        }
    }

    fn data(&mut self) -> u8 {
        let v = self.fifo.get(self.fifo_at).copied().unwrap_or(0);
        if self.fifo_at < self.fifo.len() {
            self.fifo_at += 1;
        }
        v
    }
    pub fn dma_read(&mut self) -> u32 {
        u32::from_le_bytes([self.data(), self.data(), self.data(), self.data()])
    }

    pub fn write(&mut self, reg: u32, v: u8, now: u64) {
        match (reg & 3, self.index) {
            (0, _) => self.index = v & 3,
            (1, 0) => {
                self.cmd = Some(v);
                let d = match v {
                    0x0A => 81_102,
                    _ if !self.stat_motor => 23_796,
                    _ => 40_000,
                };
                self.t_cmd = now + d;
            }
            (2, 0) => {
                if self.params.len() < 16 {
                    self.params.push(v);
                }
            }
            (3, 0) => {
                if v & 0x80 != 0 {
                    if self.fifo_at >= self.fifo.len() {
                        self.fifo.clear();
                        let r = if self.mode & 0x20 != 0 { 12..2352 } else { 24..24 + 2048 };
                        self.fifo.extend_from_slice(&self.ready[r]);
                        self.fifo_at = 0;
                    }
                } else {
                    self.fifo.clear();
                    self.fifo_at = 0;
                }
            }
            (2, 1) => {
                self.int_enable = v & 0x1F;
                self.update_irq();
            }
            (3, 1) => {
                self.int_flag &= !(v & 0x1F);
                if v & 0x40 != 0 {
                    self.params.clear();
                }
                if v & 0x1F != 0 && self.int_flag & 7 == 0 {
                    self.resp.clear();
                    if !self.queue.is_empty() || self.pending.is_some() {
                        self.t_deliver = now + 1500;
                    }
                }
            }
            (2, 2) => self.vol_next[0] = v,
            (3, 2) => self.vol_next[1] = v,
            (1, 3) => self.vol_next[3] = v,
            (2, 3) => self.vol_next[2] = v,
            (3, 3) => {
                self.xa_mute = v & 1 != 0;
                if v & 0x20 != 0 {
                    self.vol = self.vol_next;
                }
            }
            _ => {}
        }
    }

    fn update_irq(&mut self) {
        if self.int_flag & self.int_enable != 0 {
            self.irq = true;
        }
    }

    fn push(&mut self, int: u8, r: Vec<u8>, now: u64) {
        self.queue.push_back((int, r));
        self.deliver(now);
    }

    fn deliver(&mut self, now: u64) {
        if self.int_flag & 7 != 0 {
            return;
        }
        if let Some((int, r)) = self.queue.pop_front() {
            self.resp = r.into();
            self.int_flag = int;
            self.update_irq();
        } else if let Some((r, s)) = self.pending.take() {
            self.ready = s;
            self.resp = r.into();
            self.int_flag = 1;
            self.update_irq();
        }
        let _ = now;
    }

    pub fn run(&mut self, now: u64) {
        if now >= self.t_deliver {
            self.t_deliver = NEVER;
            self.deliver(now);
        }
        if now >= self.t_cmd {
            if self.int_flag & 7 != 0 {
                // Réponse précédente pas encore acquittée.
                self.t_cmd = now + 2000;
            } else {
                self.t_cmd = NEVER;
                if let Some(c) = self.cmd.take() {
                    self.command(c, now);
                }
            }
        }
        if now >= self.t_second {
            self.t_second = NEVER;
            if let Some(c) = self.second.take() {
                self.complete(c, now);
            }
        }
        if now >= self.t_sector {
            let t = self.t_sector;
            self.t_sector = NEVER;
            self.sector(t, now);
        }
    }

    fn sector_time(&self) -> u64 {
        if self.mode & 0x80 != 0 {
            SECTOR_1X / 2
        } else {
            SECTOR_1X
        }
    }

    fn seek_time(&self, to: i32) -> u64 {
        let d = (to - self.pos).unsigned_abs() as u64;
        let base = if d < 32 { SECTOR_1X } else { SECTOR_1X * 3 };
        base + d * 33_868_800 / 360_000
    }

    fn after(&mut self, c: u8, t: u64) {
        self.second = Some(c);
        self.t_second = t;
    }

    fn error(&mut self, code: u8, now: u64) {
        let s = self.stat() | 1;
        self.push(5, vec![s, code], now);
    }

    fn start(&mut self, what: u8, now: u64) {
        if self.loc_set {
            let t = self.seek_time(self.loc);
            self.pos = self.loc;
            self.loc_set = false;
            self.drive = Drive::Seek(what);
            self.t_sector = now + t;
        } else {
            self.drive = if what == 2 { Drive::Play } else { Drive::Read };
            self.t_sector = now + self.sector_time();
        }
        self.pending = None;
    }

    fn command(&mut self, c: u8, now: u64) {
        let p = std::mem::take(&mut self.params);
        let need = match c {
            2 => 3,
            0x0D => 2,
            0x0E | 0x12 | 0x14 | 0x19 => 1,
            _ => 0,
        };
        if p.len() < need {
            return self.error(0x20, now);
        }
        if self.shell_open && matches!(c, 0x03..=0x09 | 0x10..=0x16 | 0x1A | 0x1B | 0x1E) {
            return self.error(0x80, now);
        }
        let s = self.stat();
        match c {
            0x01 => {
                self.push(3, vec![s], now);
                if !self.shell_open {
                    self.shell_opened = false;
                }
            }
            0x02 => {
                let ok = |b: u8, m: i32| b & 15 < 10 && unbcd(b) < m;
                if !ok(p[0], 100) || !ok(p[1], 60) || !ok(p[2], 75) {
                    return self.error(0x10, now);
                }
                self.loc = (unbcd(p[0]) * 60 + unbcd(p[1])) * 75 + unbcd(p[2]) - 150;
                self.loc_set = true;
                if let Some(d) = &mut self.disc {
                    d.coming(self.loc);
                }
                self.push(3, vec![s], now);
            }
            0x03 => {
                self.push(3, vec![s], now);
                let track = p.first().map(|&t| unbcd(t)).unwrap_or(0);
                if let Some(d) = &self.disc {
                    if track > 0 {
                        let t = (track as usize).min(d.tracks.len()) - 1;
                        self.loc = d.tracks[t].index1;
                        self.loc_set = true;
                    }
                    let at = if self.loc_set { self.loc } else { self.pos };
                    self.play_track = d.track_at(at);
                }
                self.audio.clear();
                self.start(2, now);
            }
            0x04 | 0x05 => {
                self.push(3, vec![s], now);
                if self.drive == Drive::Play {
                    self.pos += if c == 4 { 150 } else { -150 };
                    self.pos = self.pos.max(0);
                }
            }
            0x06 | 0x1B => {
                self.push(3, vec![s], now);
                // Lecture déjà en cours au même endroit : rien ne change.
                if matches!(self.drive, Drive::Read | Drive::Seek(1)) && !self.loc_set {
                    return;
                }
                self.start(1, now);
            }
            0x07 => {
                self.push(3, vec![s], now);
                self.stat_motor = true;
                self.after(c, now + 4_000_000);
            }
            0x08 => {
                self.push(3, vec![s], now);
                let t = if self.stat_motor { 13_863_626 } else { 0x1D7B };
                self.stop_drive();
                self.after(c, now + t);
            }
            0x09 => {
                self.push(3, vec![s], now);
                let t = if self.drive == Drive::Idle {
                    7666
                } else if self.mode & 0x80 != 0 {
                    1_097_107
                } else {
                    2_168_860
                };
                self.stop_drive();
                self.after(c, now + t);
            }
            0x0A => {
                self.push(3, vec![s], now);
                self.mode = 0x20;
                self.stop_drive();
                self.stat_motor = true;
                self.loc_set = false;
                self.mute = false;
                self.after(c, now + 4_000_000);
            }
            0x0B | 0x0C => {
                self.mute = c == 0x0B;
                self.push(3, vec![s], now);
            }
            0x0D => {
                self.filter = (p[0], p[1]);
                self.push(3, vec![s], now);
            }
            0x0E => {
                self.mode = p[0];
                self.push(3, vec![s], now);
            }
            0x0F => self.push(3, vec![s, self.mode, 0, self.filter.0, self.filter.1], now),
            0x10 => {
                if !self.header_ok || matches!(self.drive, Drive::Seek(_)) {
                    return self.error(0x80, now);
                }
                let l = self.last.to_vec();
                self.push(3, l, now);
            }
            0x11 => {
                let r = self.loc_p();
                self.push(3, r, now);
            }
            0x12 => {
                self.push(3, vec![s], now);
                self.after(c, now + 8_000_000);
            }
            0x13 => {
                let n = self.disc.as_ref().map(|d| d.tracks.len()).unwrap_or(1);
                self.push(3, vec![s, 1, bcd(n as i32)], now);
            }
            0x14 => {
                let t = unbcd(p[0]) as usize;
                let Some(d) = &self.disc else { return self.error(0x80, now) };
                if t > d.tracks.len() || p[0] & 15 > 9 {
                    return self.error(0x10, now);
                }
                let at = if t == 0 { d.lead_out } else { d.tracks[t - 1].index1 };
                let m = bcd_msf(at + 150);
                self.push(3, vec![s, m[0], m[1]], now);
            }
            0x15 | 0x16 => {
                self.push(3, vec![s], now);
                let t = self.seek_time(self.loc);
                self.drive = Drive::Seek(0);
                self.t_sector = NEVER;
                self.pos = self.loc;
                self.loc_set = false;
                self.header_ok = false;
                self.after(c, now + t);
            }
            0x19 => match p[0] {
                0x20 => self.push(3, vec![0x94, 0x09, 0x19, 0xC0], now),
                0x22 => {
                    let r: &[u8] = match self.region {
                        'J' => b"for Japan",
                        'A' => b"for U/C",
                        _ => b"for Europe",
                    };
                    self.push(3, r.to_vec(), now);
                }
                4 => {
                    self.stat_motor = true;
                    self.push(3, vec![s], now);
                }
                5 => self.push(3, vec![0, 0], now),
                _ => self.error(0x10, now),
            },
            0x1A => {
                self.push(3, vec![s], now);
                self.after(c, now + 18_944);
            }
            0x1E => {
                self.push(3, vec![s], now);
                self.after(c, now + 33_868_800);
            }
            _ => self.error(0x40, now),
        }
    }

    fn stop_drive(&mut self) {
        self.drive = Drive::Idle;
        self.t_sector = NEVER;
        self.pending = None;
    }

    fn complete(&mut self, c: u8, now: u64) {
        match c {
            0x08 => self.stat_motor = false,
            0x15 | 0x16 => {
                if self.drive == Drive::Seek(0) {
                    self.drive = Drive::Idle;
                }
                if c == 0x15 {
                    self.load_header();
                }
            }
            0x1A => {
                let ok = self.disc.is_some() && self.region != ' ';
                if ok {
                    let r = match self.region {
                        'J' => b'I',
                        x => x as u8,
                    };
                    let s = self.stat();
                    self.push(2, vec![s, 0, 0x20, 0, b'S', b'C', b'E', r], now);
                } else if self.disc.is_none() {
                    self.push(5, vec![8, 0x40, 0, 0, 0, 0, 0, 0], now);
                } else {
                    self.push(5, vec![0x0A, 0x90, 0, 0, 0, 0, 0, 0], now);
                }
                return;
            }
            _ => {}
        }
        let s = self.stat();
        self.push(2, vec![s], now);
    }

    /// En-tête du secteur visé (GetlocL après un déplacement).
    fn load_header(&mut self) {
        let pos = self.pos;
        if let Some(d) = &mut self.disc {
            if !d.tracks[d.track_at(pos)].audio {
                let s = d.read(pos);
                self.last.copy_from_slice(&s[12..20]);
                self.header_ok = true;
            }
        }
    }

    /// Position (canal Q) du dernier secteur lu.
    fn loc_p(&self) -> Vec<u8> {
        let Some(d) = &self.disc else { return vec![0; 8] };
        let at = (self.pos - matches!(self.drive, Drive::Read | Drive::Play) as i32).max(0);
        if at >= d.lead_out {
            let a = bcd_msf(at + 150);
            let r = bcd_msf(at - d.lead_out);
            return vec![0xAA, 1, r[0], r[1], r[2], a[0], a[1], a[2]];
        }
        let k = d.track_at(at);
        let t = &d.tracks[k];
        let pre = at < t.index1;
        let r = bcd_msf(if pre { t.index1 - at - 1 } else { at - t.index1 });
        let a = bcd_msf(at + 150);
        vec![bcd(k as i32 + 1), !pre as u8, r[0], r[1], r[2], a[0], a[1], a[2]]
    }

    fn sector(&mut self, t: u64, now: u64) {
        let st = self.sector_time();
        let Some(d) = &mut self.disc else { return };
        match self.drive {
            Drive::Seek(w) => {
                self.drive = if w == 2 { Drive::Play } else { Drive::Read };
                self.t_sector = t + st;
            }
            Drive::Read => {
                self.sectors += 1;
                self.t_sector = t + st;
                if self.pos >= d.lead_out {
                    self.stop_drive();
                    let s = self.stat();
                    self.push(4, vec![s], now);
                    return;
                }
                let audio = d.tracks[d.track_at(self.pos)].audio;
                let s: &[u8; SECTOR] = d.read(self.pos);
                self.pos += 1;
                if audio {
                    // Piste de son lue comme des données : jouée si CD-DA permis.
                    if self.mode & 1 != 0 {
                        let s = *s;
                        self.queue_cdda(&s);
                    }
                    return;
                }
                self.last.copy_from_slice(&s[12..20]);
                self.header_ok = true;
                let sub = s[18];
                let rt_audio = s[15] == 2 && sub & 0x44 == 0x44;
                if rt_audio && self.mode & 0x40 != 0 {
                    let matched = self.mode & 8 == 0 || (s[16], s[17]) == self.filter;
                    if matched && s[17] != 255 {
                        let s = *s;
                        self.xa(&s);
                    }
                    return;
                }
                if rt_audio && self.mode & 8 != 0 {
                    return;
                }
                let data = Box::new(*s);
                let st = self.stat();
                self.pending = Some((vec![st], data));
                if self.queue.is_empty() && self.t_deliver == NEVER {
                    self.deliver(now);
                }
            }
            Drive::Play => {
                self.t_sector = t + st;
                let track = d.track_at(self.pos);
                if self.pos >= d.lead_out || (self.mode & 2 != 0 && track != self.play_track && self.pos >= d.tracks[self.play_track].end) {
                    self.stop_drive();
                    let s = self.stat();
                    self.push(4, vec![s], now);
                    return;
                }
                self.play_track = track;
                let audio = d.tracks[track].audio;
                let s = *d.read(self.pos);
                self.pos += 1;
                if audio {
                    self.queue_cdda(&s);
                }
                if self.mode & 4 != 0 {
                    let a = bcd_msf(self.pos - 1 + 150);
                    if a[2] & 15 == 0 {
                        let q = self.loc_p();
                        let peak = 0u16;
                        let st = self.stat();
                        let r = if a[2] >> 4 & 1 == 0 {
                            vec![st, q[0], q[1], q[5], q[6], q[7], peak as u8, (peak >> 8) as u8]
                        } else {
                            vec![st, q[0], q[1], q[2], q[3] | 0x80, q[4], peak as u8, (peak >> 8) as u8]
                        };
                        if self.queue.len() < 2 {
                            self.push(1, r, now);
                        }
                    }
                }
            }
            Drive::Idle => {}
        }
    }

    // --- Son ---

    fn queue_cdda(&mut self, s: &[u8; SECTOR]) {
        // Double vitesse : un échantillon sur deux.
        let step = if self.mode & 0x80 != 0 { 8 } else { 4 };
        for p in s.chunks_exact(step) {
            self.put_audio((i16::from_le_bytes([p[0], p[1]]), i16::from_le_bytes([p[2], p[3]])));
        }
    }
    fn put_audio(&mut self, s: (i16, i16)) {
        if self.audio.len() > 16384 {
            self.audio.pop_front();
        }
        self.audio.push_back(s);
    }

    /// Échantillon suivant (volumes du lecteur appliqués).
    pub fn sample(&mut self) -> (i16, i16) {
        let Some((l, r)) = self.audio.pop_front() else { return (0, 0) };
        if self.mute {
            return (0, 0);
        }
        let (l, r) = (l as i32, r as i32);
        let m = |a: u8, b: u8| ((l * a as i32 + r * b as i32) >> 7).clamp(-0x8000, 0x7FFF) as i16;
        (m(self.vol[0], self.vol[2]), m(self.vol[1], self.vol[3]))
    }

    fn xa(&mut self, s: &[u8; SECTOR]) {
        let coding = s[19];
        let stereo = coding & 1 != 0;
        let half = coding & 4 != 0;
        let eight = coding & 0x10 != 0;
        const F0: [i32; 4] = [0, 60, 115, 98];
        const F1: [i32; 4] = [0, 0, -52, -55];
        let mut out: [Vec<i16>; 2] = [Vec::with_capacity(4096), Vec::with_capacity(4096)];
        for g in 0..18 {
            let grp = &s[24 + g * 128..24 + g * 128 + 128];
            let units = if eight { 4 } else { 8 };
            for u in 0..units {
                let h = grp[4 + u];
                let shift = match h & 15 {
                    v if v > 12 => 9,
                    v => v,
                } as i32;
                let f = (h >> 4 & 3) as usize;
                let c = if stereo { u & 1 } else { 0 };
                let [mut o, mut oo] = self.xa_hist[c];
                for k in 0..28 {
                    let raw = if eight {
                        (grp[16 + k * 4 + u] as i8 as i32) << 8
                    } else {
                        let b = grp[16 + k * 4 + u / 2];
                        (((b >> ((u & 1) * 4) & 15) as i32) << 28) >> 16
                    };
                    let v = ((raw >> shift) + ((o * F0[f] + oo * F1[f] + 32) >> 6)).clamp(-0x8000, 0x7FFF);
                    oo = o;
                    o = v;
                    out[c].push(v as i16);
                }
                self.xa_hist[c] = [o, oo];
            }
        }
        if self.xa_mute {
            return;
        }
        let n = out[0].len();
        for i in 0..n {
            let l = out[0][i];
            let r = if stereo { out[1].get(i).copied().unwrap_or(0) } else { l };
            for _ in 0..if half { 2 } else { 1 } {
                self.resample(l, r);
            }
        }
    }

    /// 37800 → 44100 Hz (six échantillons en donnent sept).
    fn resample(&mut self, l: i16, r: i16) {
        self.xa_ring[0][self.xa_p & 31] = l;
        self.xa_ring[1][self.xa_p & 31] = r;
        self.xa_p = self.xa_p.wrapping_add(1);
        self.xa_six -= 1;
        if self.xa_six == 0 {
            self.xa_six = 6;
            for t in &ZIGZAG {
                let mut v = [0i32; 2];
                for c in 0..2 {
                    for (i, k) in t.iter().enumerate() {
                        v[c] += self.xa_ring[c][self.xa_p.wrapping_sub(i + 1) & 31] as i32 * *k as i32;
                    }
                    v[c] = (v[c] >> 15).clamp(-0x8000, 0x7FFF);
                }
                self.put_audio((v[0] as i16, v[1] as i16));
            }
        }
    }
}
