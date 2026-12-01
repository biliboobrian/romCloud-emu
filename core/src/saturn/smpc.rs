//! SMPC : marche et arrêt des processeurs, horloge, manettes, mémoire des réglages.
use super::scu;
use super::Sys;

pub const UP: u32 = 1;
pub const DOWN: u32 = 2;
pub const LEFT: u32 = 4;
pub const RIGHT: u32 = 8;
pub const START: u32 = 0x10;
pub const A: u32 = 0x20;
pub const B: u32 = 0x40;
pub const C: u32 = 0x80;
pub const X: u32 = 0x100;
pub const Y: u32 = 0x200;
pub const Z: u32 = 0x400;
pub const L: u32 = 0x800;
pub const R: u32 = 0x1000;

pub struct Smpc {
    pub ireg: [u8; 7],
    pub oreg: [u8; 32],
    pub sr: u8,
    pub sf: u8,
    com: u8,
    /// Commande ou suite de INTBACK à exécuter à cet instant.
    at: Option<i64>,
    /// INTBACK en cours : données des manettes à donner.
    peri: bool,
    pub smem: [u8; 4],
    pub area: u8,
    pub buttons: u32,
    pub reset_nmi: bool,
    pdr: [u8; 2],
    ddr: [u8; 2],
    iosel: u8,
    pub sound_on: bool,
    pub cd_off: bool,
    pub dot352: bool,
    pub clock_change: Option<bool>,
    pub clock_base: i64,
}

impl Smpc {
    pub fn new(area: u8) -> Smpc {
        Smpc {
            ireg: [0; 7],
            oreg: [0; 32],
            sr: 0,
            sf: 0,
            com: 0,
            at: None,
            peri: false,
            smem: [0; 4],
            area,
            buttons: 0,
            reset_nmi: false,
            pdr: [0; 2],
            ddr: [0; 2],
            iosel: 0,
            sound_on: false,
            cd_off: false,
            dot352: false,
            clock_change: None,
            clock_base: 0,
        }
    }
    /// Deux octets de la manette numérique (0 : enfoncé).
    fn pad(&self) -> [u8; 2] {
        let b = |m: u32, i: u32| if self.buttons & m != 0 { 1u8 << i } else { 0 };
        let a = b(RIGHT, 7) | b(LEFT, 6) | b(DOWN, 5) | b(UP, 4) | b(START, 3) | b(A, 2) | b(C, 1) | b(B, 0);
        let c = b(R, 7) | b(X, 6) | b(Y, 5) | b(Z, 4) | b(L, 3);
        [!a, !c]
    }
    pub fn read(&mut self, a: u32) -> u8 {
        match a & 0x7F {
            x @ 0x21..=0x5F if x & 1 != 0 => self.oreg[(x as usize - 0x21) / 2],
            0x61 => self.sr,
            0x63 => self.sf,
            0x75 => self.direct(0),
            0x77 => self.direct(1),
            0x79 => self.ddr[0],
            0x7B => self.ddr[1],
            _ => 0,
        }
    }
    /// Lecture directe d'un port : quartet choisi par TH et TR.
    fn direct(&self, port: usize) -> u8 {
        let out = self.pdr[port] & self.ddr[port];
        if port == 1 {
            return out & 0x60 | 0x1F & !self.ddr[port] | out;
        }
        let [a, b] = self.pad();
        let d = match out >> 5 & 3 {
            0 => b >> 4,
            1 => a >> 4,
            2 => a & 15,
            _ => b & 8 | 4,
        };
        out & 0x60 | 0x10 | d
    }
}

impl Sys {
    pub fn smpc_write(&mut self, a: u32, v: u8) {
        let now = self.clock();
        let s = &mut self.smpc;
        match a & 0x7F {
            x @ 0x01..=0x0D if x & 1 != 0 => {
                s.ireg[(x as usize - 1) / 2] = v;
                if x == 1 && s.peri {
                    if v & 0x40 != 0 {
                        s.peri = false;
                        s.sr &= 0x0F;
                        s.sf = 0;
                    } else if v & 0x80 != 0 {
                        s.at = Some(now + 20_000);
                    }
                }
            }
            0x1F => {
                s.com = v & 0x1F;
                s.sf = 1;
                s.at = Some(now + if s.com == 0x10 { 8_000 } else { 1_000 });
                s.peri = false;
            }
            0x63 => s.sf = 1,
            0x75 => s.pdr[0] = v,
            0x77 => s.pdr[1] = v,
            0x79 => s.ddr[0] = v,
            0x7B => s.ddr[1] = v,
            0x7D => s.iosel = v,
            _ => {}
        }
    }
    pub fn smpc_tick(&mut self, now: i64) {
        if !self.smpc.at.is_some_and(|t| now >= t) {
            return;
        }
        self.smpc.at = None;
        if self.smpc.peri {
            self.smpc_pads();
            return;
        }
        let com = self.smpc.com;
        self.smpc.oreg[31] = com;
        match com {
            0x02 => {
                self.cpus[1].on = true;
                self.cpus[1].power();
            }
            0x03 => self.cpus[1].on = false,
            0x06 => {
                self.smpc.sound_on = true;
                self.sound.reset();
            }
            0x07 => self.smpc.sound_on = false,
            0x08 => self.smpc.cd_off = false,
            0x09 => self.smpc.cd_off = true,
            0x0D => self.reset_asked = true,
            0x0E | 0x0F => self.smpc.clock_change = Some(com == 0x0E),
            0x10 => {
                if self.smpc.ireg[0] & 1 != 0 {
                    self.smpc_status();
                } else if self.smpc.ireg[1] & 8 != 0 {
                    self.smpc.peri = true;
                    self.smpc_pads();
                    return;
                }
            }
            0x16 => {}
            0x17 => {
                let i = self.smpc.ireg;
                self.smpc.smem.copy_from_slice(&i[..4]);
            }
            0x18 => {
                self.cpus[0].onchip.nmi = true;
                self.cpus[0].recalc();
            }
            0x19 => self.smpc.reset_nmi = true,
            0x1A => self.smpc.reset_nmi = false,
            _ => {}
        }
        self.smpc.sf = 0;
    }
    fn smpc_status(&mut self) {
        // Date fixe (exécutions reproductibles), avancée du temps émulé.
        let secs = self.frames as i64 / 60 + 12 * 3600;
        let s = &mut self.smpc;
        let bcd = |v: i64| (v / 10 * 16 + v % 10) as u8;
        let (day, t) = (secs / 86400 % 28, secs % 86400);
        let wd = (3 + day) % 7;
        let pen = s.ireg[1] & 8 != 0;
        let rtc = [0x19, 0x97, (wd as u8) << 4 | 1, bcd(day + 1), bcd(t / 3600), bcd(t / 60 % 60), bcd(t % 60)];
        s.oreg[0] = 0x80;
        s.oreg[1..8].copy_from_slice(&rtc);
        s.oreg[8] = 0;
        s.oreg[9] = s.area;
        s.oreg[10] = 0x34 | (s.dot352 as u8) << 6 | 0x08 & ((!s.reset_nmi) as u8) << 3 | s.sound_on as u8;
        s.oreg[11] = 0;
        let m = s.smem;
        s.oreg[12..16].copy_from_slice(&m);
        for i in 16..31 {
            s.oreg[i] = 0;
        }
        s.oreg[31] = 0x10;
        s.sr = 0x4F | if pen { 0x20 } else { 0 };
        s.peri = pen;
        if pen {
            s.sf = 1;
        }
        self.scu_raise(scu::SMPC);
    }
    fn smpc_pads(&mut self) {
        let s = &mut self.smpc;
        let [a, b] = s.pad();
        // Port 1 : une manette numérique ; port 2 : rien.
        s.oreg[..5].copy_from_slice(&[0xF1, 0x02, a, b, 0xF0]);
        s.oreg[31] = 0x10;
        s.sr = 0xC0 | s.ireg[1] >> 4;
        s.sf = 0;
        s.peri = false;
        self.scu_raise(scu::SMPC);
    }
}
