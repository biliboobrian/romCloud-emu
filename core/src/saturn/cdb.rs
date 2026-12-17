//! Bloc CD simulé au niveau de ses commandes : lecture, filtres, partitions, transferts, système de fichiers.
//! Les secteurs viennent du disque au fur et à mesure (`psx/disc.rs`).
use std::collections::VecDeque;

use crate::psx::disc::{Disc, SECTOR};

const BLOCKS: usize = 200;

pub const CMOK: u16 = 1;
const DRDY: u16 = 2;
const CSCT: u16 = 4;
const BFUL: u16 = 8;
const PEND: u16 = 0x10;
const DCHG: u16 = 0x20;
const ESEL: u16 = 0x40;
const EHST: u16 = 0x80;
const ECPY: u16 = 0x100;
const EFLS: u16 = 0x200;
const SCDQ: u16 = 0x400;
const MPED: u16 = 0x800;
const MPCM: u16 = 0x1000;
const MPST: u16 = 0x2000;

const BUSY: u8 = 0;
const PAUSE: u8 = 1;
const STANDBY: u8 = 2;
const PLAY: u8 = 3;
const SEEK: u8 = 4;
const OPEN: u8 = 6;
const NODISC: u8 = 7;
const PERI: u8 = 0x20;
const TRANS: u8 = 0x40;
const REJECT: u8 = 0xFF;
const WAIT: u8 = 0x80;

#[derive(Clone)]
struct Block {
    raw: Box<[u8]>,
    fad: u32,
    /// Sous-en-tête : fichier, canal, mode, codage.
    sub: [u8; 4],
    /// Mode 2.
    xa: bool,
    /// Données écrites par le jeu (déjà réduites à leur taille).
    put: bool,
}

#[derive(Clone, Copy)]
struct Filter {
    mode: u8,
    yes: u8,
    no: u8,
    fad: u32,
    range: u32,
    chan: u8,
    fid: u8,
    sm_mask: u8,
    sm_val: u8,
    ci_mask: u8,
    ci_val: u8,
}
impl Filter {
    fn new(i: usize) -> Filter {
        Filter { mode: 0, yes: i as u8, no: 0xFF, fad: 0, range: 0, chan: 0, fid: 0, sm_mask: 0, sm_val: 0, ci_mask: 0, ci_val: 0 }
    }
}

#[derive(Clone, Copy, Default)]
struct FileInfo {
    fad: u32,
    size: u32,
    unit: u8,
    gap: u8,
    fid: u8,
    attr: u8,
}

enum Transfer {
    None,
    /// Octets prêts à lire.
    Get { data: Vec<u8>, at: usize, delete: Option<(usize, usize, usize)> },
    Put { part: usize, left: usize, data: Vec<u8> },
}

pub struct CdBlock {
    pub disc: Option<Disc>,
    pub hirq: u16,
    pub mask: u16,
    cr: [u16; 4],
    cmd: [u16; 4],
    /// Échéance de la commande reçue, si elle n'est pas encore exécutée.
    pending: Option<i64>,
    /// La réponse n'a pas encore été lue : pas de rapport périodique.
    unread: bool,
    written: u8,
    status: u8,
    fad: u32,
    start: u32,
    end: u32,
    repeat: u8,
    max_repeat: u8,
    /// Périodes restantes d'un déplacement de la tête, état ensuite.
    seek: u32,
    after: u8,
    reading_file: bool,
    full: bool,
    next: i64,
    filters: [Filter; 24],
    parts: Vec<Vec<Block>>,
    device: u8,
    last_part: u8,
    get_len: usize,
    put_len: usize,
    xfer: Transfer,
    xfer_count: u32,
    calc: u32,
    search: (u32, u16, u8),
    files: Vec<FileInfo>,
    dir: FileInfo,
    auth: bool,
    copy_error: u8,
    pub audio: VecDeque<[i16; 2]>,
    /// Fréquence de l'horloge (cycles par seconde).
    pub clock: i64,
    pub trace: bool,
    pub sectors: u64,
    boot: u32,
}

fn be(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}

impl CdBlock {
    pub fn new(disc: Option<Disc>) -> CdBlock {
        let has = disc.is_some();
        CdBlock {
            disc,
            hirq: 0,
            mask: 0,
            cr: [0x0043, 0x4442, 0x4C4F, 0x434B],
            cmd: [0; 4],
            pending: None,
            unread: true,
            written: 0,
            status: if has { BUSY } else { NODISC },
            fad: 150,
            start: 150,
            end: 150,
            repeat: 0,
            max_repeat: 0,
            seek: 0,
            after: PAUSE,
            reading_file: false,
            full: false,
            next: 0,
            filters: std::array::from_fn(Filter::new),
            parts: vec![Vec::new(); 24],
            device: 0xFF,
            last_part: 0xFF,
            get_len: 2048,
            put_len: 2048,
            xfer: Transfer::None,
            xfer_count: 0xFF_FFFF,
            calc: 0,
            search: (0, 0, 0),
            files: Vec::new(),
            dir: FileInfo::default(),
            auth: false,
            copy_error: 0,
            audio: VecDeque::new(),
            clock: 28_636_360,
            trace: std::env::var_os("SATURN_CD").is_some(),
            sectors: 0,
            boot: 20,
        }
    }
    /// Disque changé (couvercle ouvert puis refermé).
    pub fn swap(&mut self, disc: Option<Disc>) {
        self.disc = disc;
        self.status = OPEN;
        self.auth = false;
        self.boot = 150;
        self.hirq |= DCHG;
        self.files.clear();
    }

    // --- Registres ---

    pub fn irq(&self) -> bool {
        self.hirq & self.mask != 0
    }
    pub fn read16(&mut self, a: u32) -> u16 {
        if a & 0x8000 != 0 || a & 0x3F < 4 {
            return self.data16();
        }
        match a & 0x3C {
            0x08 => self.hirq,
            0x0C => self.mask,
            0x18 => self.cr[0],
            0x1C => self.cr[1],
            0x20 => self.cr[2],
            0x24 => {
                self.unread = false;
                self.cr[3]
            }
            _ => 0,
        }
    }
    pub fn write16(&mut self, a: u32, v: u16, now: i64) {
        if a & 0x8000 != 0 || a & 0x3F < 4 {
            self.put16(v);
            return;
        }
        match a & 0x3C {
            0x08 => self.hirq &= v,
            0x0C => self.mask = v,
            o @ (0x18 | 0x1C | 0x20 | 0x24) => {
                let i = (o as usize - 0x18) / 4;
                self.cmd[i] = v;
                self.written |= 1 << i;
                if i == 3 {
                    self.written = 0;
                    self.pending = Some(now + self.clock / 20_000);
                }
            }
            _ => {}
        }
    }
    fn data16(&mut self) -> u16 {
        if let Transfer::Get { data, at, .. } = &mut self.xfer {
            let g = |i: usize| data.get(i).copied().unwrap_or(0) as u16;
            let v = g(*at) << 8 | g(*at + 1);
            if *at < data.len() {
                *at += 2;
                self.xfer_count += 1;
            }
            return v;
        }
        0
    }
    fn put16(&mut self, v: u16) {
        if let Transfer::Put { data, left, part } = &mut self.xfer {
            data.extend_from_slice(&v.to_be_bytes());
            self.xfer_count += 1;
            if data.len() >= self.put_len && *left > 0 {
                let mut raw = std::mem::take(data);
                raw.resize(SECTOR, 0);
                *left -= 1;
                let p = *part;
                self.parts[p].push(Block { raw: raw.into_boxed_slice(), fad: 0, sub: [0; 4], xa: false, put: true });
            }
        }
    }
    /// Transfert par la DMA : 32 bits.
    pub fn read32(&mut self, a: u32) -> u32 {
        if a & 0x8000 != 0 || a & 0x3F < 4 {
            return (self.data16() as u32) << 16 | self.data16() as u32;
        }
        let v = self.read16(a) as u32;
        v << 16 | v
    }

    // --- Temps ---

    fn track(&self) -> Option<usize> {
        let d = self.disc.as_ref()?;
        Some(d.track_at(self.fad as i32 - 150))
    }
    fn is_audio(&self) -> bool {
        match (&self.disc, self.track()) {
            (Some(d), Some(t)) => d.tracks[t].audio,
            _ => false,
        }
    }
    fn free(&self) -> usize {
        BLOCKS.saturating_sub(self.parts.iter().map(Vec::len).sum())
    }
    fn report(&mut self, extra: u8) {
        let st = self.status | extra | if matches!(self.xfer, Transfer::None) { 0 } else { TRANS };
        self.report_status(st);
    }
    fn report_status(&mut self, st: u8) {
        let (ctrl, track, index, data) = match (&self.disc, self.track()) {
            _ if matches!(self.status, OPEN | NODISC) => (0xFF, 0xFF, 0xFF, false),
            (Some(d), Some(t)) => {
                let audio = d.tracks[t].audio;
                let idx = (self.fad as i32 - 150 >= d.tracks[t].index1) as u16;
                (if audio { 0x01 } else { 0x41 }, t as u16 + 1, idx, !audio)
            }
            _ => (0xFF, 0xFF, 0xFF, false),
        };
        let fad = if ctrl == 0xFF { 0xFF_FFFF } else { self.fad };
        let flag = if data && matches!(self.status & 15, PLAY) { 0x80 } else { 0 };
        self.cr = [(st as u16) << 8 | flag | self.repeat as u16 & 15, ctrl << 8 | track, index << 8 | (fad >> 16) as u16 & 0xFF, fad as u16];
    }

    /// Avance jusqu'à `now` : commande reçue, secteurs, rapports périodiques.
    pub fn tick(&mut self, now: i64) {
        if self.pending.is_some_and(|t| now >= t) {
            self.pending = None;
            self.execute();
        }
        if now < self.next {
            return;
        }
        let playing = self.status == PLAY;
        let period = if playing && !self.is_audio() { self.clock / 150 } else { self.clock / 75 };
        self.next = if self.next == 0 || now - self.next > period { now + period } else { self.next + period };
        if self.boot > 0 {
            self.boot -= 1;
            if self.boot == 0 {
                self.fad = 150;
                self.status = if self.disc.is_some() { PAUSE } else { NODISC };
                if self.hirq == 0 {
                    self.hirq = 0x07D1 | DCHG;
                }
            }
            return;
        }
        match self.status {
            SEEK => {
                self.seek = self.seek.saturating_sub(1);
                if self.seek == 0 {
                    self.status = self.after;
                }
            }
            PLAY => self.play_sector(),
            PAUSE if self.full => {
                if self.free() > 0 {
                    self.full = false;
                    self.status = PLAY;
                }
            }
            _ => {}
        }
        self.hirq |= SCDQ;
        if !self.unread && self.pending.is_none() && self.written == 0 {
            self.report(PERI);
        }
    }

    fn play_sector(&mut self) {
        if self.fad >= self.end {
            if self.repeat < self.max_repeat || self.max_repeat == 15 {
                self.repeat = self.repeat + 1 & 15;
                self.fad = self.start;
            } else {
                self.stop_play();
                return;
            }
        }
        let audio = self.is_audio();
        let fad = self.fad;
        let free = self.free();
        let Some(d) = &mut self.disc else { return };
        if audio {
            let s = *d.read(fad as i32 - 150);
            // Au plus un dixième de seconde d'avance.
            if self.audio.len() < 8000 {
                for c in s.chunks_exact(4) {
                    self.audio.push_back([i16::from_le_bytes([c[0], c[1]]), i16::from_le_bytes([c[2], c[3]])]);
                }
            }
            self.fad += 1;
        } else {
            if free == 0 {
                self.full = true;
                self.status = PAUSE;
                self.hirq |= BFUL;
                return;
            }
            let raw = *d.read(fad as i32 - 150);
            self.sectors += 1;
            let xa = raw[15] == 2;
            let sub = if xa { [raw[16], raw[17], raw[18], raw[19]] } else { [0; 4] };
            let b = Block { raw: raw.to_vec().into_boxed_slice(), fad, sub, xa, put: false };
            self.fad += 1;
            self.filter(b);
            self.hirq |= CSCT;
            if self.free() == 0 {
                self.hirq |= BFUL;
            }
        }
        if self.fad >= self.end && !(self.repeat < self.max_repeat || self.max_repeat == 15) {
            self.stop_play();
        }
    }
    fn stop_play(&mut self) {
        self.status = PAUSE;
        self.full = false;
        self.hirq |= PEND;
        if self.reading_file {
            self.reading_file = false;
            self.hirq |= EFLS;
        }
    }
    fn filter(&mut self, b: Block) {
        let mut f = self.device as usize;
        for _ in 0..24 {
            if f >= 24 {
                return;
            }
            let x = self.filters[f];
            let mut sub_ok = true;
            if x.mode & 1 != 0 && b.sub[0] != x.fid || x.mode & 2 != 0 && b.sub[1] != x.chan || x.mode & 4 != 0 && b.sub[2] & x.sm_mask != x.sm_val || x.mode & 8 != 0 && b.sub[3] & x.ci_mask != x.ci_val {
                sub_ok = false;
            }
            if x.mode & 0x10 != 0 {
                sub_ok = !sub_ok;
            }
            let fad_ok = x.mode & 0x40 == 0 || b.fad >= x.fad && b.fad < x.fad + x.range;
            if sub_ok && fad_ok {
                if (x.yes as usize) < 24 {
                    self.last_part = x.yes;
                    self.parts[x.yes as usize].push(b);
                }
                return;
            }
            f = x.no as usize;
        }
    }

    /// Données d'un bloc, selon la longueur demandée.
    fn bytes(&self, b: &Block) -> Vec<u8> {
        if b.put {
            return b.raw[..self.get_len.min(SECTOR)].to_vec();
        }
        match self.get_len {
            2048 if b.xa && b.sub[2] & 0x20 != 0 => b.raw[24..24 + 2324].to_vec(),
            2048 if b.xa => b.raw[24..24 + 2048].to_vec(),
            2048 => b.raw[16..16 + 2048].to_vec(),
            2336 => b.raw[16..].to_vec(),
            2340 => b.raw[12..].to_vec(),
            _ => b.raw.to_vec(),
        }
    }
    /// Secteurs `offset`, `count` d'une partition (0xFFFF : dernier, jusqu'à la fin).
    fn range(&self, part: usize, offset: u16, count: u16) -> Option<(usize, usize)> {
        let n = self.parts.get(part)?.len();
        let a = if offset == 0xFFFF { n.checked_sub(1)? } else { offset as usize };
        if a >= n {
            return None;
        }
        let c = if count == 0xFFFF { n - a } else { count as usize };
        (a + c <= n).then_some((a, c))
    }

    // --- Commandes ---

    fn wait_or_reject(&mut self, code: u8) {
        self.report(0);
        self.cr[0] = (code as u16) << 8 | self.cr[0] & 0xFF;
    }
    fn plain(&mut self, cr2: u16, cr3: u16, cr4: u16) {
        self.cr = [(self.status as u16) << 8, cr2, cr3, cr4];
    }
    /// Position donnée : FAD, ou piste et index.
    fn position(&self, v: u32, end: bool) -> Option<u32> {
        let d = self.disc.as_ref()?;
        if v & 0x80_0000 != 0 {
            return Some(v & 0x7F_FFFF);
        }
        let t = (v >> 8 & 0xFF) as usize;
        let t = t.max(1);
        if end {
            return Some(match d.tracks.get(t - 1) {
                Some(x) => match d.tracks.get(t) {
                    Some(n) => n.index0.min(n.index1).max(x.index1),
                    None => d.lead_out,
                },
                None => d.lead_out,
            } as u32 + 150);
        }
        Some(d.tracks.get(t - 1).map_or(0, |x| x.index1) as u32 + 150)
    }
    fn begin(&mut self, fad: u32, after: u8) {
        let far = self.fad.abs_diff(fad);
        self.fad = fad;
        if let Some(d) = &mut self.disc {
            d.coming(fad as i32 - 150);
        }
        self.seek = 2 + (far / 12000).min(12);
        if far > 75 {
            self.seek += 4;
        }
        self.status = SEEK;
        self.after = after;
        self.full = false;
    }
    fn get(&mut self, data: Vec<u8>, delete: Option<(usize, usize, usize)>) {
        self.xfer = Transfer::Get { data, at: 0, delete };
        self.xfer_count = 0;
        self.hirq |= DRDY;
    }

    fn execute(&mut self) {
        let [c1, c2, c3, c4] = self.cmd;
        let op = c1 >> 8;
        let low = c1 as u8;
        let hi3 = (c3 >> 8) as usize;
        let pos1 = (low as u32) << 16 | c2 as u32;
        let pos2 = (c3 as u32 & 0xFF) << 16 | c4 as u32;
        self.hirq &= !CMOK;
        match op {
            0x00 => self.report(0),
            0x01 => self.plain(0x0201, 0x0000, 0x0400),
            0x02 => {
                let t = self.toc();
                self.get(t, None);
                self.cr = [((self.status | TRANS) as u16) << 8, 0xCC, 0, 0];
            }
            0x03 => {
                let lead = self.disc.as_ref().map_or(0, |d| d.lead_out as u32 + 150);
                match low {
                    0 => self.plain(0, 0x0100 | (lead >> 16) as u16, lead as u16),
                    1 => self.plain(0, 0x0100, 0),
                    _ => self.plain(0, 0xFFFF, 0xFFFF),
                }
            }
            0x04 => {
                if low & 1 != 0 {
                    self.reset();
                }
                self.report(0);
                self.hirq |= ESEL;
            }
            0x05 => {
                self.report(0);
            }
            0x06 => self.end_transfer(),
            0x10 => self.play(pos1, pos2, (c3 >> 8) as u8),
            0x11 => {
                match pos1 {
                    0xFF_FFFF => {
                        if matches!(self.status, PLAY | SEEK | PAUSE) {
                            self.status = PAUSE;
                        }
                        self.full = false;
                    }
                    0 => self.status = STANDBY,
                    _ => {
                        if let Some(f) = self.position(pos1, false) {
                            self.begin(f, PAUSE);
                        }
                    }
                }
                self.report(0);
            }
            0x12 => self.report(0),
            0x20 => {
                if low == 1 {
                    self.get(vec![0; 24], None);
                    self.cr = [((self.status | TRANS) as u16) << 8, 12, 0, 0];
                } else {
                    let q = self.subcode();
                    self.get(q, None);
                    self.cr = [((self.status | TRANS) as u16) << 8, 5, 0, 0];
                }
            }
            0x30 => {
                self.device = hi3 as u8;
                self.report(0);
                self.hirq |= ESEL;
            }
            0x31 => self.plain(0, (self.device as u16) << 8, 0),
            0x32 => self.plain(0, (self.last_part as u16) << 8, 0),
            0x40..=0x47 => self.filter_command(op, c1, c2, c3, c4),
            0x48 => {
                self.reset_selector(low, hi3);
                self.report(0);
                self.hirq |= ESEL;
            }
            0x50 => self.plain(self.free() as u16, 0x1800, BLOCKS as u16),
            0x51 => {
                let n = self.parts.get(hi3).map_or(0, Vec::len);
                self.plain(0, 0, n as u16);
            }
            0x52 => {
                match self.range(hi3, c2, c4) {
                    Some((a, n)) => {
                        self.calc = self.parts[hi3][a..a + n].iter().map(|b| self.bytes(b).len() as u32 / 2).sum();
                        self.report(0);
                        self.hirq |= ESEL;
                    }
                    None => self.wait_or_reject(REJECT),
                };
            }
            0x53 => self.cr = [(self.status as u16) << 8 | (self.calc >> 16) as u16 & 0xFF, self.calc as u16, 0, 0],
            0x54 => match self.range(hi3, c2, 1) {
                Some((a, _)) => {
                    let b = &self.parts[hi3][a];
                    self.cr = [(self.status as u16) << 8 | (b.fad >> 16) as u16 & 0xFF, b.fad as u16, (b.sub[0] as u16) << 8 | b.sub[1] as u16, (b.sub[2] as u16) << 8 | b.sub[3] as u16];
                }
                None => self.wait_or_reject(REJECT),
            },
            0x55 => {
                // Secteur de FAD le plus proche sans dépasser.
                let want = pos2;
                let mut best: Option<(usize, u32)> = None;
                if let Some(p) = self.parts.get(hi3) {
                    for (i, b) in p.iter().enumerate().skip(if c2 == 0xFFFF { p.len().saturating_sub(1) } else { c2 as usize }) {
                        if b.fad <= want && best.is_none_or(|x| b.fad > x.1) {
                            best = Some((i, b.fad));
                        }
                    }
                }
                let (i, f) = best.unwrap_or((0xFFFF, 0));
                self.search = (f, i as u16, hi3 as u8);
                self.report(0);
                self.hirq |= ESEL;
            }
            0x56 => {
                let (f, i, p) = self.search;
                self.cr = [(self.status as u16) << 8, i, (p as u16) << 8 | (f >> 16) as u16 & 0xFF, f as u16];
            }
            0x60 => {
                let len = |v: u8, old: usize| match v {
                    0 => 2048,
                    1 => 2336,
                    2 => 2340,
                    3 => 2352,
                    _ => old,
                };
                self.get_len = len(low, self.get_len);
                self.put_len = len((c2 >> 8) as u8, self.put_len);
                self.report(0);
                self.hirq |= ESEL;
            }
            0x61 | 0x63 => match self.range(hi3, c2, c4) {
                _ if hi3 >= 24 => self.wait_or_reject(REJECT),
                Some((a, n)) => {
                    let mut data = Vec::with_capacity(n * self.get_len);
                    for b in &self.parts[hi3][a..a + n] {
                        data.extend(self.bytes(b));
                    }
                    let del = (op == 0x63).then_some((hi3, a, n));
                    self.get(data, del);
                    self.report(0);
                    self.hirq |= EHST;
                }
                None => self.wait_or_reject(REJECT),
            },
            0x62 => match self.range(hi3, c2, c4) {
                Some((a, n)) => {
                    self.parts[hi3].drain(a..a + n);
                    self.report(0);
                    self.hirq |= EHST;
                }
                None => {
                    self.wait_or_reject(REJECT);
                }
            },
            0x64 => {
                if hi3 < 24 && self.free() >= c4 as usize {
                    self.xfer = Transfer::Put { part: hi3, left: c4 as usize, data: Vec::new() };
                    self.xfer_count = 0;
                    self.hirq |= DRDY;
                    self.report(0);
                } else {
                    self.wait_or_reject(WAIT);
                }
            }
            0x65 | 0x66 => {
                let to = low as usize;
                match self.range(hi3, c2, c4) {
                    Some((a, n)) if to < 24 => {
                        let v: Vec<Block> = if op == 0x66 { self.parts[hi3].drain(a..a + n).collect() } else { self.parts[hi3][a..a + n].to_vec() };
                        self.copy_error = 0;
                        self.parts[to].extend(v);
                        self.report(0);
                    }
                    _ => {
                        self.copy_error = 1;
                        self.wait_or_reject(REJECT);
                    }
                }
                self.hirq |= ECPY;
            }
            0x67 => self.plain(0, 0, 0),
            0x70 | 0x71 => {
                self.change_dir(pos2, op == 0x71);
                self.report(0);
                self.hirq |= EFLS;
            }
            0x72 => {
                let n = self.files.len().saturating_sub(2) as u16;
                self.plain(n, 0x0100, 2);
            }
            0x73 => {
                let mut v = Vec::new();
                let put = |v: &mut Vec<u8>, f: &FileInfo| {
                    be(v, f.fad);
                    be(v, f.size);
                    v.extend_from_slice(&[f.unit, f.gap, f.fid, f.attr]);
                };
                if pos2 == 0xFF_FFFF {
                    for f in self.files.iter().skip(2).take(254) {
                        put(&mut v, f);
                    }
                    let n = v.len() / 2;
                    v.resize(254 * 12, 0);
                    self.get(v, None);
                    self.cr = [((self.status | TRANS) as u16) << 8, n as u16, 0, 0];
                } else if let Some(f) = self.files.get(pos2 as usize).copied() {
                    put(&mut v, &f);
                    self.get(v, None);
                    self.cr = [((self.status | TRANS) as u16) << 8, 6, 0, 0];
                } else {
                    self.wait_or_reject(REJECT);
                }
            }
            0x74 => match self.files.get(pos2 as usize).copied() {
                Some(f) if hi3 < 24 => {
                    let n = f.size.div_ceil(2048);
                    self.start = f.fad + pos1;
                    self.end = f.fad + n;
                    self.repeat = 0;
                    self.max_repeat = 0;
                    self.device = hi3 as u8;
                    self.filters[hi3].mode = 0;
                    self.filters[hi3].fad = self.start;
                    self.filters[hi3].range = n.saturating_sub(pos1);
                    self.reading_file = true;
                    let s = self.start;
                    self.begin(s, PLAY);
                    self.report(0);
                }
                _ => self.wait_or_reject(REJECT),
            },
            0x75 => {
                if matches!(self.status, PLAY | SEEK) {
                    self.status = PAUSE;
                }
                self.full = false;
                self.reading_file = false;
                self.report(0);
                self.hirq |= EFLS;
            }
            0xE0 => {
                if c2 == 0 {
                    // Disque reconnu : l'anneau est lu par le lecteur, le bloc CD en rend le résultat.
                    self.auth = true;
                    self.hirq |= EFLS | CSCT;
                    self.fad = self.disc.as_ref().map_or(150, |d| d.lead_out as u32 + 150).min(449_850);
                    self.status = PAUSE;
                } else {
                    self.hirq |= MPED | MPST;
                }
                self.report(0);
            }
            0xE1 => {
                let v = if c2 != 0 {
                    0
                } else if self.disc.is_none() {
                    0
                } else if self.saturn_disc() {
                    4
                } else {
                    2
                };
                self.cr = [(self.status as u16) << 8, v, 0, 0];
            }
            0x93 => {
                self.hirq |= MPED;
                self.report(0);
            }
            _ => self.report(0),
        }
        let _ = MPCM;
        if self.trace {
            println!("CD {c1:04X} {c2:04X} {c3:04X} {c4:04X} → {:04X?} HIRQ {:04X} FAD {} libre {}", self.cr, self.hirq | CMOK, self.fad, self.free());
        }
        self.unread = true;
        self.hirq |= CMOK;
    }

    /// Le premier secteur porte l'en-tête des disques Saturn.
    fn saturn_disc(&mut self) -> bool {
        match &mut self.disc {
            Some(d) if !d.tracks[0].audio => {
                let s = d.read(0);
                s[16..].starts_with(b"SEGA SEGASATURN") || s[24..].starts_with(b"SEGA SEGASATURN")
            }
            _ => false,
        }
    }
    fn reset(&mut self) {
        self.parts.iter_mut().for_each(Vec::clear);
        self.filters = std::array::from_fn(Filter::new);
        self.device = 0xFF;
        self.xfer = Transfer::None;
        self.xfer_count = 0xFF_FFFF;
        self.get_len = 2048;
        self.put_len = 2048;
        self.reading_file = false;
        self.full = false;
        self.repeat = 0;
        self.fad = 150;
        if self.disc.is_some() {
            self.status = PAUSE;
        }
    }
    fn toc(&self) -> Vec<u8> {
        let mut v = Vec::new();
        let Some(d) = &self.disc else { return vec![0xFF; 408] };
        let ctrl = |a: bool| if a { 0x01u32 } else { 0x41 };
        for i in 0..99 {
            match d.tracks.get(i) {
                Some(t) => be(&mut v, ctrl(t.audio) << 24 | (t.index1 as u32 + 150)),
                None => be(&mut v, u32::MAX),
            }
        }
        let last = d.tracks.len();
        be(&mut v, ctrl(d.tracks[0].audio) << 24 | 1 << 16);
        be(&mut v, ctrl(d.tracks[last - 1].audio) << 24 | (last as u32) << 16);
        be(&mut v, ctrl(d.tracks[last - 1].audio) << 24 | (d.lead_out as u32 + 150));
        v
    }
    fn subcode(&self) -> Vec<u8> {
        let (Some(d), Some(t)) = (&self.disc, self.track()) else { return vec![0xFF; 10] };
        let x = &d.tracks[t];
        let rel = (self.fad as i32 - 150 - x.index1).unsigned_abs();
        let f = self.fad;
        vec![if x.audio { 1 } else { 0x41 }, t as u8 + 1, (self.fad as i32 - 150 >= x.index1) as u8, (rel >> 16) as u8, (rel >> 8) as u8, rel as u8, 0, (f >> 16) as u8, (f >> 8) as u8, f as u8]
    }
    fn end_transfer(&mut self) {
        let n = self.xfer_count;
        match std::mem::replace(&mut self.xfer, Transfer::None) {
            Transfer::Get { delete: Some((p, a, n)), .. } => {
                let len = self.parts[p].len();
                if a < len {
                    self.parts[p].drain(a..(a + n).min(len));
                }
                self.hirq |= EHST;
            }
            Transfer::Put { .. } => self.hirq |= EHST,
            _ => {}
        }
        self.xfer_count = 0xFF_FFFF;
        self.hirq &= !DRDY;
        self.hirq |= EHST;
        self.cr = [(self.status as u16) << 8 | (n >> 16) as u16 & 0xFF, n as u16, 0, 0];
    }
    fn play(&mut self, from: u32, to: u32, mode: u8) {
        if self.disc.is_none() {
            self.report(0);
            return;
        }
        if from != 0xFF_FFFF {
            self.start = self.position(from, false).unwrap_or(150);
        }
        if to != 0xFF_FFFF {
            self.end = if to & 0x80_0000 != 0 { self.start + (to & 0x7F_FFFF) } else if to == 0 { self.position(0x6300, true).unwrap_or(150) } else { self.position(to, true).unwrap_or(150) };
        }
        if mode & 0x7F != 0x7F {
            self.max_repeat = mode & 15;
            self.repeat = 0;
        }
        self.reading_file = false;
        if mode & 0x80 == 0 {
            let f = if from == 0xFF_FFFF { self.fad } else { self.start };
            self.audio.clear();
            self.begin(f, PLAY);
        } else {
            self.status = PLAY;
        }
        self.report(0);
    }
    fn filter_command(&mut self, op: u16, c1: u16, c2: u16, c3: u16, c4: u16) {
        let i = (c3 >> 8) as usize;
        if i >= 24 {
            self.wait_or_reject(REJECT);
            return;
        }
        let st = (self.status as u16) << 8;
        let f = &mut self.filters[i];
        match op {
            0x40 => {
                f.fad = (c1 as u32 & 0xFF) << 16 | c2 as u32;
                f.range = (c3 as u32 & 0xFF) << 16 | c4 as u32;
            }
            0x42 => {
                f.chan = c1 as u8;
                f.sm_mask = (c2 >> 8) as u8;
                f.ci_mask = c2 as u8;
                f.fid = c3 as u8;
                f.sm_val = (c4 >> 8) as u8;
                f.ci_val = c4 as u8;
            }
            0x44 => {
                if c1 & 0x80 != 0 {
                    *f = Filter { yes: f.yes, no: f.no, ..Filter::new(i) };
                } else {
                    f.mode = c1 as u8 & 0x7F;
                }
            }
            0x46 => {
                if c1 & 1 != 0 {
                    f.yes = (c2 >> 8) as u8;
                }
                if c1 & 2 != 0 {
                    f.no = c2 as u8;
                }
            }
            0x41 => {
                self.cr = [st | (f.fad >> 16) as u16 & 0xFF, f.fad as u16, (f.range >> 16) as u16 & 0xFF, f.range as u16];
                return;
            }
            0x43 => {
                self.cr = [st | f.chan as u16, (f.sm_mask as u16) << 8 | f.ci_mask as u16, f.fid as u16, (f.sm_val as u16) << 8 | f.ci_val as u16];
                return;
            }
            0x45 => {
                self.cr = [st | f.mode as u16, 0, 0, 0];
                return;
            }
            _ => {
                self.cr = [st, (f.yes as u16) << 8 | f.no as u16, 0, 0];
                return;
            }
        }
        self.report(0);
        self.hirq |= ESEL;
    }
    fn reset_selector(&mut self, flags: u8, part: usize) {
        if flags == 0 {
            if part < 24 {
                self.parts[part].clear();
            }
            return;
        }
        if flags & 4 != 0 {
            self.parts.iter_mut().for_each(Vec::clear);
        }
        for i in 0..24 {
            let d = Filter::new(i);
            let f = &mut self.filters[i];
            if flags & 0x10 != 0 {
                *f = Filter { yes: f.yes, no: f.no, ..d };
            }
            if flags & 0x40 != 0 {
                f.yes = d.yes;
            }
            if flags & 0x80 != 0 {
                f.no = 0xFF;
            }
        }
        if flags & 0x20 != 0 {
            self.device = 0xFF;
        }
    }

    // --- Système de fichiers ---

    fn dir_sector(&mut self, fad: u32) -> Vec<u8> {
        let Some(d) = &mut self.disc else { return vec![0; 2048] };
        let s = d.read(fad as i32 - 150);
        let o = if s[15] == 2 { 24 } else { 16 };
        s[o..o + 2048].to_vec()
    }
    fn change_dir(&mut self, fid: u32, reread: bool) {
        let target = if fid == 0xFF_FFFF || self.files.is_empty() {
            let pvd = self.dir_sector(150 + 16);
            let le = |i: usize| u32::from_be_bytes([pvd[i + 4], pvd[i + 5], pvd[i + 6], pvd[i + 7]]);
            FileInfo { fad: le(156 + 2) + 150, size: le(156 + 10), attr: 2, ..Default::default() }
        } else if reread {
            self.dir
        } else {
            match self.files.get(fid as usize) {
                Some(f) => *f,
                None => return,
            }
        };
        self.dir = target;
        self.files.clear();
        'all: for s in 0..target.size.div_ceil(2048).clamp(1, 64) {
            let d = self.dir_sector(target.fad + s);
            let mut i = 0;
            while i + 33 < 2048 && d[i] != 0 {
                let r = &d[i..(i + d[i] as usize).min(2048)];
                if r.len() < 34 {
                    break;
                }
                let be32 = |k: usize| u32::from_be_bytes([r[k], r[k + 1], r[k + 2], r[k + 3]]);
                let name = r[32] as usize;
                // Attributs XA, s'ils sont présents.
                let xa = 33 + name + (name + 1 & 1);
                let (mut attr, mut fid) = (r[25], 0);
                if r.len() >= xa + 14 && &r[xa + 6..xa + 8] == b"XA" {
                    attr |= r[xa + 4] & 0xF8;
                    fid = r[xa + 8];
                }
                self.files.push(FileInfo { fad: be32(6) + 150, size: be32(14), unit: r[26], gap: r[27], fid, attr });
                if self.files.len() >= 256 {
                    break 'all;
                }
                i += d[i] as usize;
            }
        }
    }
}
