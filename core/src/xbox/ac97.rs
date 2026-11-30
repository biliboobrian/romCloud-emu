//! Son AC97 : sortie PCM par descripteurs (48 kHz stéréo 16 bits). La sortie numérique suit les mêmes
//! descripteurs, sans être écoutée.

pub struct Ac97 {
    regs: Vec<u8>,
    ram: usize,
    len: usize,
    /// Position dans le tampon courant (échantillons de 16 bits), par sortie.
    pos: [u32; 2],
    started: [bool; 2],
    /// Arrêté au bout de la liste : le prochain descripteur relance au suivant.
    ended: [bool; 2],
}

const OUT: [usize; 2] = [0x110, 0x170];

impl Ac97 {
    pub fn new(ram: usize, len: usize) -> Ac97 {
        Ac97 { regs: vec![0; 0x1000], ram, len, pos: [0; 2], started: [false; 2], ended: [false; 2] }
    }
    fn g32(&self, a: usize) -> u32 {
        u32::from_le_bytes(self.regs[a..a + 4].try_into().unwrap())
    }
    fn rd(&self, a: u32) -> u32 {
        let a = a as usize & 0x0FFF_FFFF;
        if a + 4 > self.len {
            return 0;
        }
        // SAFETY : borne vérifiée.
        unsafe { ((self.ram + a) as *const u32).read_unaligned() }
    }
    pub fn read(&self, a: u32, size: u32) -> u32 {
        let a = a as usize & 0xFFF;
        let mut v = 0;
        for k in 0..size as usize {
            let b = match a + k {
                // Codec prêt.
                0x131 => 1,
                o => self.regs[o & 0xFFF],
            };
            v |= (b as u32) << (8 * k);
        }
        v
    }
    pub fn write(&mut self, a: u32, size: u32, v: u32) {
        for k in 0..size as usize {
            let (a, b) = (a as usize + k & 0xFFF, (v >> (8 * k)) as u8);
            match a {
                // Registre d'état : bits effacés par écriture de 1.
                0x116 | 0x176 => self.regs[a] &= !(b & 0x1C),
                0x11B | 0x17B => {
                    let s = (a == 0x17B) as usize;
                    if b & 2 != 0 {
                        // Remise à zéro du canal.
                        for o in 0..11 {
                            self.regs[OUT[s] + o] = 0;
                        }
                        self.pos[s] = 0;
                        self.regs[a] = 0;
                        self.started[s] = false;
                        self.ended[s] = false;
                    } else {
                        self.regs[a] = b;
                        self.started[s] |= b & 1 != 0;
                        self.sync(s);
                    }
                }
                0x114 | 0x174 | 0x117 | 0x177 => {}
                _ => {
                    self.regs[a] = b;
                    if a == 0x115 || a == 0x175 {
                        self.sync((a == 0x175) as usize);
                    }
                }
            }
        }
    }
    /// Un nouveau descripteur relance un canal arrêté au bout de sa liste.
    fn sync(&mut self, s: usize) {
        let o = OUT[s];
        let run = self.regs[o + 0xB] & 1 != 0;
        if run && self.ended[s] && self.regs[o + 4] != self.regs[o + 5] {
            self.ended[s] = false;
            self.regs[o + 6] &= !1;
            self.regs[o + 4] = (self.regs[o + 4] + 1) & 31;
            self.pos[s] = 0;
        }
        if !run {
            self.regs[o + 6] |= 1;
            if !self.started[s] {
                self.regs[o + 6] = 1;
            }
        } else if !self.ended[s] {
            self.regs[o + 6] &= !1;
        }
    }
    pub fn irq(&self) -> bool {
        OUT.iter().any(|&o| {
            let (st, cr) = (self.regs[o + 6], self.regs[o + 0xB]);
            (st & 8 != 0 && cr & 0x10 != 0) || (st & 4 != 0 && cr & 4 != 0)
        })
    }
    /// Joue `n` échantillons stéréo.
    pub fn run(&mut self, n: usize, out: &mut Vec<i16>) {
        for s in 0..2 {
            let base = out.len();
            let mut k = 0;
            let o = OUT[s];
            while k < n && self.regs[o + 0xB] & 1 != 0 && self.regs[o + 6] & 1 == 0 {
                let civ = self.regs[o + 4] as u32;
                let d = self.g32(o).wrapping_add(civ * 8);
                let (addr, ctl) = (self.rd(d), self.rd(d + 4));
                let len = ctl & 0xFFFF;
                if self.pos[s] < len {
                    let w = self.rd(addr.wrapping_add(self.pos[s] * 2));
                    self.pos[s] += 2;
                    if s == 0 {
                        out.push(w as u16 as i16);
                        out.push((w >> 16) as u16 as i16);
                    }
                    k += 1;
                }
                let left = len.saturating_sub(self.pos[s]);
                self.regs[o + 8] = left as u8;
                self.regs[o + 9] = (left >> 8) as u8;
                if self.pos[s] >= len {
                    // Tampon fini : interruption demandée, descripteur suivant.
                    if ctl >> 31 != 0 {
                        self.regs[o + 6] |= 8;
                    }
                    if civ == self.regs[o + 5] as u32 {
                        self.regs[o + 6] |= 5;
                        self.ended[s] = true;
                    } else {
                        self.regs[o + 4] = (civ as u8 + 1) & 31;
                        self.pos[s] = 0;
                    }
                    if len == 0 {
                        k += 1;
                    }
                }
            }
            if s == 0 {
                out.resize(base + 2 * n, 0);
            }
        }
    }
}
