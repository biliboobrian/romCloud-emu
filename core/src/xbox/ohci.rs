//! Contrôleur USB OHCI et une manette (classe XID) branchée sur le premier port : les jeux la pilotent par
//! leur propre code (XAPI ou libusbohci), sans rien court-circuiter.
//!
//! Boutons : 0-3 haut bas gauche droite, 4 Start, 5 Back, 6 stick gauche, 7 stick droit, 8 A, 9 B, 10 X,
//! 11 Y, 12 noir, 13 blanc, 14 gâchette gauche, 15 droite, 16-19 stick gauche (haut bas gauche droite),
//! 20-23 stick droit.

const R_CTRL: usize = 1;
const R_CMD: usize = 2;
const R_INT: usize = 3;
const R_INTE: usize = 4;
const R_HCCA: usize = 6;
const R_CTRL_HEAD: usize = 8;
const R_BULK_HEAD: usize = 10;
const R_FMNUM: usize = 15;
const R_RHA: usize = 18;
const R_PORT: usize = 21;

pub struct Ohci {
    r: [u32; 32],
    ram: usize,
    len: usize,
    pub buttons: u32,
    done: u32,
    addr: u8,
    new_addr: Option<u8>,
    config: u8,
    /// Réponse de la requête de contrôle en cours, et ce qui en est déjà lu.
    reply: Vec<u8>,
    sent: usize,
    setup: [u8; 8],
    pub transfers: u64,
}

const DEVICE: [u8; 18] = [18, 1, 0x10, 1, 0, 0, 0, 8, 0x5E, 4, 0x89, 2, 0, 1, 0, 0, 0, 1];
const CONFIG: [u8; 32] = [9, 2, 32, 0, 1, 1, 0, 0x80, 0xFA, 9, 4, 0, 0, 2, 0x58, 0x42, 0, 0, 7, 5, 0x82, 3, 32, 0, 4, 7, 5, 0x02, 3, 32, 0, 4];
const XID: [u8; 16] = [16, 0x42, 0, 1, 1, 2, 20, 6, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];

impl Ohci {
    pub fn new(ram: usize, len: usize) -> Ohci {
        let mut o = Ohci { r: [0; 32], ram, len, buttons: 0, done: 0, addr: 0, new_addr: None, config: 0, reply: Vec::new(), sent: 0, setup: [0; 8], transfers: 0 };
        o.reset();
        o
    }
    fn reset(&mut self) {
        self.r = [0; 32];
        self.r[0] = 0x110;
        self.r[13] = 0x2EDF;
        self.r[R_RHA] = 0x0100_0204;
        // Manette présente : connectée, changement signalé.
        self.r[R_PORT] = 0x0001_0001;
    }
    pub fn read(&mut self, a: u32) -> u32 {
        let i = (a / 4) as usize;
        match i {
            5 => self.r[R_INTE],
            0..=31 => self.r[i],
            _ => 0,
        }
    }
    pub fn write(&mut self, a: u32, v: u32) {
        let i = (a / 4) as usize;
        match i {
            0 | R_FMNUM => {}
            R_CMD => {
                if v & 1 != 0 {
                    // Remise à zéro du contrôleur (les ports gardent leur état).
                    let p = self.r[R_PORT];
                    self.reset();
                    self.r[R_PORT] = p | 1;
                }
                self.r[R_CMD] = (self.r[R_CMD] | v) & 0x3000E;
                if v & 8 != 0 {
                    self.r[R_INT] |= 1 << 30;
                }
            }
            R_INT => self.r[R_INT] &= !v,
            R_INTE => self.r[R_INTE] |= v,
            5 => self.r[R_INTE] &= !v,
            R_RHA => {}
            20 => {
                // Alimentation de tous les ports.
                if v & 0x1_0000 != 0 {
                    for p in 0..4 {
                        self.r[R_PORT + p] |= 0x100;
                    }
                }
            }
            21..=24 => {
                let p = &mut self.r[i];
                // Changements effacés par écriture de 1.
                *p &= !(v & 0x1F_0000);
                if v & 1 != 0 {
                    *p &= !2;
                }
                if v & 2 != 0 && *p & 1 != 0 {
                    *p |= 2;
                }
                if v & 0x10 != 0 && *p & 1 != 0 {
                    // Remise à zéro du port : terminée aussitôt, appareil à l'adresse 0.
                    *p = *p & !0x10 | 2 | 0x10_0000;
                    self.addr = 0;
                    self.config = 0;
                    self.new_addr = None;
                    self.r[R_INT] |= 0x40;
                }
                if v & 0x100 != 0 {
                    self.r[i] |= 0x100;
                }
            }
            0..=31 => self.r[i] = v,
            _ => {}
        }
    }
    pub fn irq(&self) -> bool {
        self.r[R_INTE] >> 31 != 0 && self.r[R_INT] & self.r[R_INTE] & 0x7FFF_FFFF != 0
    }

    fn rd(&self, a: u32) -> u32 {
        let a = a as usize & 0x0FFF_FFFC;
        if a + 4 > self.len {
            return 0;
        }
        // SAFETY : borne vérifiée.
        unsafe { ((self.ram + a) as *const u32).read_unaligned() }
    }
    fn wr(&mut self, a: u32, v: u32) {
        let a = a as usize & 0x0FFF_FFFC;
        if a + 4 <= self.len {
            // SAFETY : borne vérifiée.
            unsafe { ((self.ram + a) as *mut u32).write_unaligned(v) }
        }
    }
    fn rd8(&self, a: u32) -> u8 {
        (self.rd(a & !3) >> (8 * (a & 3))) as u8
    }
    fn wr8(&mut self, a: u32, v: u8) {
        let w = self.rd(a & !3);
        let s = 8 * (a & 3);
        self.wr(a & !3, w & !(0xFF << s) | (v as u32) << s);
    }

    /// Une trame de 1 ms.
    pub fn frame(&mut self) {
        if self.r[R_CTRL] >> 6 & 3 != 2 {
            return;
        }
        self.r[R_FMNUM] = (self.r[R_FMNUM] + 1) & 0xFFFF;
        let h = self.r[R_HCCA];
        let n = self.r[R_FMNUM];
        if self.r[R_CTRL] & 4 != 0 {
            let ed = self.rd(h + 4 * (n & 31));
            self.list(ed);
        }
        if self.r[R_CTRL] & 0x10 != 0 && self.r[R_CMD] & 2 != 0 {
            let ed = self.r[R_CTRL_HEAD];
            if !self.list(ed) {
                self.r[R_CMD] &= !2;
            }
        }
        if self.r[R_CTRL] & 0x20 != 0 && self.r[R_CMD] & 4 != 0 {
            let ed = self.r[R_BULK_HEAD];
            if !self.list(ed) {
                self.r[R_CMD] &= !4;
            }
        }
        self.wr(h + 0x80, n);
        self.r[R_INT] |= 4;
        if self.done != 0 && self.r[R_INT] & 2 == 0 {
            let d = std::mem::take(&mut self.done);
            let other = self.r[R_INT] & self.r[R_INTE] & !2 & 0x7FFF_FFFF != 0;
            self.wr(h + 0x84, d | other as u32);
            self.r[R_INT] |= 2;
        }
    }
    /// Parcourt une liste de points d'accès ; vrai si du travail a été fait.
    fn list(&mut self, mut ed: u32) -> bool {
        let mut work = false;
        let mut guard = 0;
        while ed & !15 != 0 && guard < 256 {
            guard += 1;
            let f = self.rd(ed);
            let mut tds = 0;
            // Arrêté (H) ou sauté (K).
            while f >> 14 & 1 == 0 && f >> 15 & 1 == 0 && tds < 64 {
                let (tail, head) = (self.rd(ed + 4) & !15, self.rd(ed + 8));
                if head & 1 != 0 || head & !15 == tail || head & !15 == 0 {
                    break;
                }
                work = true;
                tds += 1;
                if !self.td(ed, f, head) {
                    break;
                }
                // Points d'interruption : un transfert par trame.
                if f >> 7 & 15 != 0 {
                    break;
                }
            }
            ed = self.rd(ed + 12);
        }
        work
    }
    /// Exécute un descripteur ; faux : à reprendre plus tard (NAK) ou point arrêté.
    fn td(&mut self, ed: u32, f: u32, head: u32) -> bool {
        let td = head & !15;
        let (t0, cbp, next, be) = (self.rd(td), self.rd(td + 4), self.rd(td + 8), self.rd(td + 12));
        let (fa, en) = ((f & 0x7F) as u8, f >> 7 & 15);
        let dir = match f >> 11 & 3 {
            1 => 1,
            2 => 2,
            _ => t0 >> 19 & 3,
        };
        let len = if cbp == 0 { 0 } else if (be ^ cbp) & 0xFFFF_F000 != 0 { (0x1000 - (cbp & 0xFFF)) + (be & 0xFFF) + 1 } else { be + 1 - cbp };
        let at = |k: u32| -> u32 {
            let a = cbp + k;
            if (a ^ cbp) & 0xFFFF_F000 != 0 { (be & !0xFFF) | (a & 0xFFF) } else { a }
        };
        self.transfers += 1;
        let mut cc = 0;
        let mut moved = 0;
        if fa != self.addr || self.r[R_PORT] & 1 == 0 {
            cc = 5; // appareil muet
        } else if en == 0 {
            match dir {
                0 => {
                    let s: [u8; 8] = std::array::from_fn(|k| self.rd8(at(k as u32)));
                    self.setup = s;
                    moved = 8;
                    cc = if self.request() { 0 } else { 4 };
                    if cc == 4 {
                        // Requête refusée : blocage à l'étape suivante.
                        cc = 0;
                        self.reply.clear();
                        self.sent = usize::MAX;
                    }
                }
                1 => moved = len,
                _ => {
                    if self.sent == usize::MAX {
                        cc = 4;
                    } else {
                        let n = (self.reply.len() - self.sent).min(len as usize);
                        for k in 0..n {
                            let b = self.reply[self.sent + k];
                            self.wr8(at(k as u32), b);
                        }
                        self.sent += n;
                        moved = n as u32;
                        if len == 0 {
                            // Étape d'état d'une écriture : l'adresse prend effet.
                            if let Some(a) = self.new_addr.take() {
                                self.addr = a;
                            }
                        }
                    }
                }
            }
        } else if dir == 2 {
            let r = self.report();
            let n = r.len().min(len as usize);
            for (k, b) in r[..n].iter().enumerate() {
                self.wr8(at(k as u32), *b);
            }
            moved = n as u32;
        } else {
            moved = len;
        }
        if cc == 0 && moved < len && t0 >> 18 & 1 == 0 && dir == 2 {
            cc = 9; // moins de données que demandé
        }
        // Descripteur rendu dans la file des faits.
        let toggle = if t0 >> 25 & 1 != 0 { t0 >> 24 & 1 } else { head >> 1 & 1 };
        let nt = toggle ^ 1;
        self.wr(td, t0 & 0x00FF_FFFF | (2 | nt) << 24 | cc << 28);
        self.wr(td + 4, if moved >= len { 0 } else { at(moved) });
        self.wr(td + 8, self.done);
        self.done = td;
        self.wr(ed + 8, next & !15 | nt << 1 | (cc != 0) as u32);
        cc == 0
    }
    fn request(&mut self) -> bool {
        let s = self.setup;
        let (ty, req, val, len) = (s[0], s[1], u16::from_le_bytes([s[2], s[3]]), u16::from_le_bytes([s[6], s[7]]) as usize);
        self.sent = 0;
        self.reply = match (ty, req) {
            (0x80, 6) => match val >> 8 {
                1 => DEVICE.to_vec(),
                2 => CONFIG.to_vec(),
                3 => vec![4, 3, 9, 4],
                _ => return false,
            },
            (0x00, 5) => {
                self.new_addr = Some(val as u8 & 0x7F);
                Vec::new()
            }
            (0x00, 9) => {
                self.config = val as u8;
                Vec::new()
            }
            (0x80, 8) => vec![self.config],
            (0x80..=0x82, 0) => vec![0, 0],
            (0x00..=0x02, 1 | 3) | (0x01, 11) => Vec::new(),
            // XID : descripteur, capacités, rapport, vibreurs.
            (0xC1, 6) if val == 0x4200 => XID.to_vec(),
            (0xC1, 1) if val >> 8 == 1 => {
                let mut v = vec![0xFF; 20];
                v[0] = 0;
                v[1] = 20;
                v[3] = 0;
                v
            }
            (0xC1, 1) => vec![0, 6, 0xFF, 0xFF, 0xFF, 0xFF],
            (0xA1, 1) => self.report(),
            (0x21, 9) | (0x21, 10) | (0x21, 11) => Vec::new(),
            _ => return false,
        };
        self.reply.truncate(len);
        true
    }
    /// Rapport de la manette (20 octets).
    fn report(&self) -> Vec<u8> {
        let b = self.buttons;
        let on = |k: u32| if b >> k & 1 != 0 { 0xFF } else { 0 };
        let mut r = vec![0, 20, b as u8, 0, on(8), on(9), on(10), on(11), on(12), on(13), on(14), on(15)];
        let axis = |p: u32, n: u32| -> i16 { (b >> p & 1) as i16 * 32767 - (b >> n & 1) as i16 * 32767 };
        for v in [axis(19, 18), axis(16, 17), axis(23, 22), axis(20, 21)] {
            r.extend(v.to_le_bytes());
        }
        r
    }
}
