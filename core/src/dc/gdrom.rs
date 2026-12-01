//! Lecteur GD-ROM : registres ATA, commandes par paquets (SPI), lecture par le processeur ou par DMA, musique.
use super::disc::{Disc, HIGH, SECTOR};

const BSY: u32 = 0x80;
const DRDY: u32 = 0x40;
const DSC: u32 = 0x10;
const DRQ: u32 = 0x08;
const CHECK: u32 = 0x01;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    Idle,
    Packet,
    /// Données vers le processeur (file `data`), par tranches.
    PioIn,
    PioOut,
    Dma,
}

pub struct GdRom {
    pub disc: Disc,
    phase: Phase,
    status: u32,
    error: u32,
    reason: u32,
    features: u32,
    count: u32,
    sector_num: u32,
    drive: u32,
    packet: Vec<u8>,
    data: Vec<u8>,
    at: usize,
    chunk_end: usize,
    chunk: usize,
    out_cmd: u8,
    /// Lecture en cours : prochain secteur, secteurs restants, octets bruts.
    next: i32,
    left: u32,
    raw: bool,
    /// Commande à exécuter plus tard (temps de lecture).
    pub busy: Option<u64>,
    todo: Option<Todo>,
    pub irq: bool,
    sense: (u8, u8),
    mode: [u8; 32],
    /// Musique : joue, FAD courant, fin, répétitions, échantillon dans le secteur.
    pub playing: bool,
    paused: bool,
    pub cd_fad: i32,
    cd_start: i32,
    cd_end: i32,
    cd_repeat: u32,
    cd_sector: Vec<u8>,
    cd_at: usize,
    ended: bool,
    last_fad: i32,
    pub log: bool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Todo {
    Packet,
    Status,
    Identify,
}

fn be24(d: &[u8], i: usize) -> i32 {
    (d[i] as i32) << 16 | (d[i + 1] as i32) << 8 | d[i + 2] as i32
}

impl GdRom {
    pub fn new(disc: Disc) -> GdRom {
        let mut mode = [0u8; 32];
        mode[4] = 0x00;
        mode[5] = 0xB4;
        mode[6] = 0x19;
        mode[9] = 0x08;
        mode[10..18].copy_from_slice(b"SE      ");
        mode[18..26].copy_from_slice(b"Rev 6.43");
        mode[26..32].copy_from_slice(b"990408");
        GdRom {
            disc,
            phase: Phase::Idle,
            status: DRDY | DSC,
            error: 0,
            reason: 0,
            features: 0,
            count: 0x1_4EB,
            sector_num: 0,
            drive: 0,
            packet: Vec::new(),
            data: Vec::new(),
            at: 0,
            chunk_end: 0,
            chunk: 0,
            out_cmd: 0,
            next: 0,
            left: 0,
            raw: false,
            busy: None,
            todo: None,
            irq: false,
            sense: (0, 0),
            mode,
            playing: false,
            paused: false,
            cd_fad: 150,
            cd_start: 150,
            cd_end: 150,
            cd_repeat: 0,
            cd_sector: Vec::new(),
            cd_at: 0,
            ended: false,
            last_fad: 150,
            log: std::env::var("DC_GDLOG").is_ok(),
        }
    }

    fn has_disc(&self) -> bool {
        !self.disc.tracks.is_empty()
    }
    /// Type de disque : 8 GD-ROM, 2 CD-ROM XA, 0 disque audio.
    fn format(&self) -> u32 {
        if !self.has_disc() {
            0
        } else if self.disc.gd {
            8
        } else if self.disc.tracks.iter().all(|t| t.audio) {
            0
        } else {
            2
        }
    }
    /// État du lecteur : 1 pause, 2 arrêt, 3 lecture, 7 sans disque.
    fn state(&self) -> u32 {
        if !self.has_disc() {
            7
        } else if self.playing {
            3
        } else {
            1
        }
    }

    // --- Registres ---

    pub fn read(&mut self, a: u32, size: u32) -> u32 {
        match a & 0xFF {
            0x18 => self.status,
            0x80 => {
                let v = self.pio_read();
                if size == 4 {
                    v | self.pio_read() << 16
                } else {
                    v
                }
            }
            0x84 => self.error,
            0x88 => self.reason,
            0x8C => self.state() | self.format() << 4,
            0x90 => self.count & 255,
            0x94 => self.count >> 8 & 255,
            0x98 => self.drive,
            0x9C => {
                self.irq = false;
                self.status
            }
            _ => 0,
        }
    }
    /// `now` : date courante (cycles) ; l'exécution des commandes est datée dans `busy`.
    pub fn write(&mut self, a: u32, v: u32, now: u64) {
        match a & 0xFF {
            0x18 => {
                if v & 4 != 0 {
                    self.reset();
                }
            }
            0x80 => self.pio_write(v, now),
            0x84 => self.features = v & 255,
            0x88 => self.sector_num = v & 255,
            0x90 => self.count = self.count & 0xFF00 | v & 255,
            0x94 => self.count = self.count & 255 | (v & 255) << 8,
            0x98 => self.drive = v & 255,
            0x9C => self.command(v & 255, now),
            _ => {}
        }
    }
    fn reset(&mut self) {
        self.phase = Phase::Idle;
        self.status = DRDY | DSC;
        self.error = 1;
        self.reason = 1;
        self.count = 0xEB14;
        self.busy = None;
        self.todo = None;
        self.playing = false;
    }
    fn later(&mut self, t: Todo, now: u64, cycles: u64) {
        self.todo = Some(t);
        self.busy = Some(now + cycles);
    }
    fn command(&mut self, c: u32, now: u64) {
        if self.log {
            println!("[gd] commande {c:02x} (features {:x})", self.features);
        }
        match c {
            0xA0 => {
                self.packet.clear();
                self.phase = Phase::Packet;
                self.status = DRDY | DSC | DRQ;
                self.reason = 1;
            }
            0x08 => {
                self.reset();
                self.status = DRDY | DSC;
            }
            0xA1 => {
                self.status = BSY;
                self.later(Todo::Identify, now, 2000);
            }
            0x90 => {
                self.error = 1;
                self.status = DRDY | DSC;
                self.irq = true;
            }
            0xEF => {
                self.status = DRDY | DSC;
                self.irq = true;
            }
            _ => {
                // NOP et inconnues : abandon.
                self.error = 4;
                self.status = DRDY | DSC | CHECK;
                self.irq = true;
            }
        }
    }

    fn pio_read(&mut self) -> u32 {
        if self.phase != Phase::PioIn || self.at + 1 >= self.data.len() + 1 {
            return 0;
        }
        let b = |i: usize| *self.data.get(i).unwrap_or(&0) as u32;
        let v = b(self.at) | b(self.at + 1) << 8;
        self.at += 2;
        if self.at >= self.chunk_end {
            self.next_chunk();
        }
        v
    }
    /// Tranche suivante : données en file, puis secteurs restants, puis fin.
    fn next_chunk(&mut self) {
        if self.at >= self.data.len() && self.left > 0 {
            self.load_sectors(16);
        }
        if self.at < self.data.len() {
            let n = (self.data.len() - self.at).min(self.chunk);
            self.chunk_end = self.at + n;
            self.count = n as u32 & 0xFFFF;
            self.reason = 2;
            self.status = DRDY | DSC | DRQ;
            self.irq = true;
        } else {
            self.finish();
        }
    }
    fn finish(&mut self) {
        self.phase = Phase::Idle;
        self.reason = 3;
        self.status = DRDY | DSC;
        self.error = 0;
        self.irq = true;
    }
    fn fail(&mut self, key: u8, code: u8) {
        self.sense = (key, code);
        self.phase = Phase::Idle;
        self.reason = 3;
        self.error = (key as u32) << 4 | 4;
        self.status = DRDY | DSC | CHECK;
        self.irq = true;
    }
    fn pio_write(&mut self, v: u32, now: u64) {
        match self.phase {
            Phase::Packet => {
                self.packet.extend_from_slice(&(v as u16).to_le_bytes());
                if self.packet.len() >= 12 {
                    self.phase = Phase::Idle;
                    self.status = BSY;
                    // Lecture : déplacement et premier secteur ; le reste est presque immédiat.
                    let seek = matches!(self.packet[0], 0x30 | 0x31);
                    let cycles = if seek && be24(&self.packet, 2) != self.last_fad { 800_000 } else if seek { 100_000 } else { 10_000 };
                    self.later(Todo::Packet, now, cycles);
                }
            }
            Phase::PioOut => {
                self.data.extend_from_slice(&(v as u16).to_le_bytes());
                if self.data.len() >= self.chunk_end {
                    if self.out_cmd == 0x12 {
                        let at = self.packet[2] as usize;
                        for (i, b) in self.data.clone().into_iter().enumerate() {
                            if at + i < 10 {
                                self.mode[at + i] = b;
                            }
                        }
                    }
                    self.status = BSY;
                    self.phase = Phase::Idle;
                    self.later(Todo::Status, now, 2000);
                }
            }
            _ => {}
        }
    }

    /// Échéance de `busy`.
    pub fn fire(&mut self) {
        self.busy = None;
        match self.todo.take() {
            Some(Todo::Packet) => {
                let p = self.packet.clone();
                self.execute(&p);
            }
            Some(Todo::Status) => self.finish(),
            Some(Todo::Identify) => {
                let mut d = vec![0u8; 80];
                d[0] = 0xB4;
                d[1] = 0x19;
                d[16..24].copy_from_slice(b"SE      ");
                d[24..32].copy_from_slice(b"Rev 6.43");
                d[32..38].copy_from_slice(b"990408");
                self.reply(d, 80);
            }
            None => {}
        }
    }

    /// Réponse en données, limitée à `max` octets.
    fn reply(&mut self, mut d: Vec<u8>, max: usize) {
        d.truncate(max);
        if d.is_empty() {
            return self.finish();
        }
        self.data = d;
        self.at = 0;
        self.left = 0;
        self.phase = Phase::PioIn;
        self.chunk = match self.count & 0xFFFE {
            0 => 0xFFFE,
            n => n as usize,
        };
        self.next_chunk();
    }

    /// Adresse d'un paquet : FAD, ou minutes, secondes, trames.
    fn fad(p: &[u8], i: usize, msf: bool) -> i32 {
        if msf {
            (p[i] as i32 * 60 + p[i + 1] as i32) * 75 + p[i + 2] as i32
        } else {
            be24(p, i)
        }
    }

    fn execute(&mut self, p: &[u8]) {
        if self.log {
            println!("[gd] paquet {p:02x?}");
        }
        let part = |d: &[u8], at: u8, n: u8| -> Vec<u8> { d.iter().skip(at as usize).take(n as usize).copied().collect() };
        match p[0] {
            // État.
            0x00 => {
                if self.has_disc() {
                    self.finish()
                } else {
                    self.fail(2, 0x3A)
                }
            }
            0x10 => {
                let fad = if self.playing || self.paused { self.cd_fad } else { self.last_fad };
                let t = self.disc.track_at(fad);
                let ctrl = self.disc.tracks.get(t).map_or(0, |t| if t.audio { 0x01 } else { 0x41 });
                let d = [self.state() as u8, (self.format() << 4) as u8 | (self.cd_repeat as u8 & 15), ctrl, t as u8 + 1, 1, (fad >> 16) as u8, (fad >> 8) as u8, fad as u8, 0, 0];
                self.reply(part(&d, p[2], p[4]), 10)
            }
            0x11 => self.reply(part(&self.mode.clone(), p[2], p[4]), 32),
            0x12 => {
                let n = p[4] as usize;
                if n == 0 {
                    return self.finish();
                }
                self.out_cmd = 0x12;
                self.data.clear();
                self.chunk_end = n;
                self.count = n as u32;
                self.phase = Phase::PioOut;
                self.reason = 0;
                self.status = DRDY | DSC | DRQ;
                self.irq = true;
            }
            0x13 => {
                let d = [0xF0, 0, self.sense.0, 0, 0, 0, 0, 0, self.sense.1, 0];
                self.sense = (0, 0);
                self.reply(part(&d, 0, p[4]), 10)
            }
            0x14 => {
                let high = p[1] & 1 != 0;
                let d = self.toc(high);
                let n = (p[3] as usize) << 8 | p[4] as usize;
                self.reply(d, n)
            }
            0x15 => {
                let d = self.session(p[2]);
                self.reply(part(&d, 0, p[4]), 6)
            }
            0x16 => self.fail(5, 0x20),
            0x20 => {
                // Musique : 1 FAD, 2 MSF, 7 reprise.
                match p[1] & 7 {
                    k @ (1 | 2) => {
                        self.cd_start = Self::fad(p, 2, k == 2);
                        self.cd_end = Self::fad(p, 8, k == 2);
                        self.cd_repeat = (p[6] & 15) as u32;
                        self.cd_fad = self.cd_start;
                        self.cd_sector.clear();
                        self.playing = true;
                        self.paused = false;
                        self.ended = false;
                    }
                    7 => {
                        self.playing = self.paused || self.playing;
                        self.paused = false;
                    }
                    _ => {}
                }
                self.finish()
            }
            0x21 => {
                match p[1] & 7 {
                    k @ (1 | 2) => {
                        self.cd_fad = Self::fad(p, 2, k == 2);
                        self.cd_sector.clear();
                        self.playing = false;
                        self.paused = true;
                        self.last_fad = self.cd_fad;
                    }
                    3 => {
                        self.playing = false;
                        self.paused = false;
                        self.cd_fad = 150;
                    }
                    4 => {
                        self.paused = self.playing || self.paused;
                        self.playing = false;
                    }
                    _ => {}
                }
                self.finish()
            }
            0x22 => self.finish(),
            0x30 | 0x31 => {
                if !self.has_disc() {
                    return self.fail(2, 0x3A);
                }
                let fad = Self::fad(p, 2, p[1] & 1 != 0);
                let n = if p[0] == 0x30 { be24(p, 8) as u32 } else { (p[6] as u32) << 8 | p[7] as u32 };
                self.raw = p[1] >> 4 == 15 || p[1] & 0xF0 == 0x10;
                self.next = fad;
                self.left = n;
                self.data.clear();
                self.at = 0;
                self.last_fad = fad + n as i32;
                self.playing = false;
                if n == 0 {
                    return self.finish();
                }
                if fad >= self.disc.leadout {
                    return self.fail(5, 0x21);
                }
                if self.features & 1 != 0 {
                    self.phase = Phase::Dma;
                    self.reason = 2;
                    self.status = DRDY | DSC | DRQ;
                } else {
                    self.phase = Phase::PioIn;
                    self.chunk = match self.count & 0xFFFE {
                        0 => 0xFFFE,
                        n => n as usize,
                    };
                    self.next_chunk();
                }
            }
            0x40 => {
                let n = (p[3] as usize) << 8 | p[4] as usize;
                let d = self.subcode(p[1] & 15);
                self.reply(d, n)
            }
            // Contrôle du disque par la console : accepté sans donnée propre au disque.
            0x70 => self.finish(),
            0x71 => self.reply(vec![0; 1018], 1018),
            _ => self.fail(5, 0x20),
        }
    }

    /// Musique demandée par l'appel système.
    pub fn play(&mut self, start: i32, end: i32, repeat: u32) {
        (self.cd_start, self.cd_end, self.cd_repeat) = (start, end, repeat & 15);
        self.cd_fad = start;
        self.cd_sector.clear();
        (self.playing, self.paused, self.ended) = (true, false, false);
    }
    pub fn pause(&mut self, on: bool) {
        if on {
            self.paused |= self.playing;
            self.playing = false;
        } else {
            self.playing |= self.paused;
            self.paused = false;
        }
    }
    pub fn stop(&mut self) {
        self.playing = false;
        self.paused = false;
    }
    /// État et type du disque (appel système REQ_STAT).
    pub fn status_words(&self) -> (u32, u32) {
        (self.state(), self.disc.track_at(self.cd_fad) as u32 + 1)
    }

    pub fn toc(&self, high: bool) -> Vec<u8> {
        let mut d = vec![0xFFu8; 408];
        let inside = |fad: i32| if self.disc.gd { (fad >= HIGH) == high } else { !high };
        let list: Vec<(usize, i32, u8)> = self.disc.tracks.iter().enumerate().filter(|(_, t)| inside(t.fad)).map(|(i, t)| (i + 1, t.fad, if t.audio { 0x01 } else { 0x41 })).collect();
        let put = |d: &mut Vec<u8>, i: usize, c: u8, v: i32| d[4 * i..4 * i + 4].copy_from_slice(&[c, (v >> 16) as u8, (v >> 8) as u8, v as u8]);
        for &(n, fad, c) in &list {
            put(&mut d, n - 1, c, fad);
        }
        if let (Some(a), Some(b)) = (list.first(), list.last()) {
            put(&mut d, 99, a.2, (a.0 as i32) << 16);
            put(&mut d, 100, b.2, (b.0 as i32) << 16);
            let out = if self.disc.gd && !high { self.disc.tracks[1].end.max(self.disc.tracks[0].end) } else { self.disc.leadout };
            put(&mut d, 101, b.2, out);
        }
        d
    }
    pub fn session(&self, n: u8) -> Vec<u8> {
        let gd = self.disc.gd;
        let two = gd || self.disc.tracks.len() > 1 && self.disc.tracks[0].audio;
        let (t, fad) = match n {
            0 => (1 + two as u8, self.disc.leadout),
            1 => (1, 150),
            _ => {
                let k = if gd { 2 } else { self.disc.tracks.len().saturating_sub(1) };
                (k as u8 + 1, self.disc.tracks.get(k).map_or(150, |t| t.fad))
            }
        };
        vec![self.state() as u8, 0, t, (fad >> 16) as u8, (fad >> 8) as u8, fad as u8]
    }
    pub fn subcode(&mut self, fmt: u8) -> Vec<u8> {
        let audio = if self.playing {
            0x11
        } else if self.paused {
            0x12
        } else if std::mem::take(&mut self.ended) {
            0x13
        } else {
            0x15
        };
        let fad = if self.playing || self.paused { self.cd_fad } else { self.last_fad };
        let k = self.disc.track_at(fad);
        let (start, ctrl) = self.disc.tracks.get(k).map_or((150, 0x01), |t| (t.fad, if t.audio { 0x01 } else { 0x41 }));
        let rel = fad - start;
        match fmt {
            0 => {
                let mut d = vec![0u8; 100];
                (d[1], d[2], d[3]) = (audio, 0, 100);
                // Voie Q, un bit par octet (bit 6).
                let q = [ctrl, k as u8 + 1, 1, (rel >> 16) as u8, (rel >> 8) as u8, rel as u8, 0, (fad >> 16) as u8, (fad >> 8) as u8, fad as u8, 0, 0];
                for i in 0..96 {
                    d[4 + i] = (q[i / 8] >> (7 - i % 8) & 1) << 6;
                }
                d
            }
            _ => vec![0, audio, 0, 14, ctrl, k as u8 + 1, 1, (rel >> 16) as u8, (rel >> 8) as u8, rel as u8, 0, (fad >> 16) as u8, (fad >> 8) as u8, fad as u8],
        }
    }

    /// Secteurs suivants ajoutés à la file.
    fn load_sectors(&mut self, max: u32) {
        self.data.drain(..self.at.min(self.data.len()));
        self.at = 0;
        for _ in 0..max.min(self.left) {
            let mut s = [0u8; SECTOR];
            self.disc.read(self.next, &mut s);
            if self.raw {
                self.data.extend_from_slice(&s);
            } else {
                let at = if s[15] == 2 { 24 } else { 16 };
                self.data.extend_from_slice(&s[at..at + 2048]);
            }
            self.next += 1;
            self.left -= 1;
        }
    }
    /// Le lecteur attend un transfert DMA.
    pub fn dma_ready(&self) -> bool {
        self.phase == Phase::Dma
    }
    /// Octets pris par le DMA (au plus `n`).
    pub fn dma_read(&mut self, n: usize) -> Vec<u8> {
        while self.data.len() - self.at < n && self.left > 0 {
            self.load_sectors(32);
        }
        let k = n.min(self.data.len() - self.at);
        let out = self.data[self.at..self.at + k].to_vec();
        self.at += k;
        if self.at >= self.data.len() && self.left == 0 {
            self.data.clear();
            self.at = 0;
            self.finish();
        }
        out
    }

    /// Échantillon stéréo de la musique du disque.
    pub fn cdda(&mut self) -> [i16; 2] {
        if !self.playing {
            return [0; 2];
        }
        if self.cd_sector.is_empty() || self.cd_at >= SECTOR {
            if !self.cd_sector.is_empty() {
                self.cd_fad += 1;
            }
            if self.cd_fad >= self.cd_end {
                if self.cd_repeat == 0 {
                    self.playing = false;
                    self.ended = true;
                    self.last_fad = self.cd_fad;
                    self.cd_sector.clear();
                    return [0; 2];
                }
                // 15 : sans fin.
                if self.cd_repeat < 15 {
                    self.cd_repeat -= 1;
                }
                self.cd_fad = self.cd_start;
            }
            let mut s = [0u8; SECTOR];
            self.disc.read(self.cd_fad, &mut s);
            let audio = self.disc.tracks.get(self.disc.track_at(self.cd_fad)).is_some_and(|t| t.audio);
            self.cd_sector = if audio { s.to_vec() } else { vec![0; SECTOR] };
            self.cd_at = 0;
        }
        let i = self.cd_at;
        self.cd_at += 4;
        let s = &self.cd_sector;
        [i16::from_le_bytes([s[i], s[i + 1]]), i16::from_le_bytes([s[i + 2], s[i + 3]])]
    }
}
