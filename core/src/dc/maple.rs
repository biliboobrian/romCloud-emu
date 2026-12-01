//! Bus Maple : manette dans chaque port branché, carte mémoire (VMU) dans son premier emplacement.

pub const VMU_SIZE: usize = 128 * 1024;

#[derive(Clone, Copy, Default)]
pub struct Pad {
    /// Boutons enfoncés (bits de la console, 1 = enfoncé).
    pub buttons: u16,
    /// Gâchettes droite et gauche.
    pub rt: u8,
    pub lt: u8,
    pub x: u8,
    pub y: u8,
}

pub struct Maple {
    pub pad: Pad,
    pub vmu: Vec<u8>,
    pub dirty: bool,
    pub log: bool,
}

/// Carte mémoire formatée, vide.
pub fn formatted() -> Vec<u8> {
    let mut d = vec![0u8; VMU_SIZE];
    let root = 255 * 512;
    d[root..root + 16].fill(0x55);
    // Date de formatage (BCD).
    d[root + 0x30..root + 0x38].copy_from_slice(&[0x19, 0x99, 0x09, 0x09, 0x00, 0x00, 0x00, 0x03]);
    let w: [u16; 10] = [0xFF, 0, 0xFF, 0xFE, 1, 0xFD, 13, 0, 200, 31];
    for (i, v) in w.iter().enumerate() {
        d[root + 0x40 + 2 * i..root + 0x42 + 2 * i].copy_from_slice(&v.to_le_bytes());
    }
    let fat = 254 * 512;
    let mut put = |i: usize, v: u16| d[fat + 2 * i..fat + 2 * i + 2].copy_from_slice(&v.to_le_bytes());
    for i in 0..256 {
        put(i, 0xFFFC);
    }
    for i in 242..=253 {
        put(i, i as u16 - 1);
    }
    put(241, 0xFFFA);
    put(254, 0xFFFA);
    put(255, 0xFFFA);
    d
}

const F_CONTROLLER: u32 = 0x0100_0000;
const F_STORAGE: u32 = 0x0200_0000;
const F_LCD: u32 = 0x0400_0000;
const F_CLOCK: u32 = 0x0800_0000;

fn text(s: &str, n: usize) -> Vec<u8> {
    let mut v = s.as_bytes().to_vec();
    v.resize(n, b' ');
    v
}

impl Maple {
    pub fn new() -> Maple {
        Maple { pad: Pad { x: 128, y: 128, ..Default::default() }, vmu: formatted(), dirty: false, log: std::env::var("DC_MAPLELOG").is_ok() }
    }

    fn info(vmu: bool) -> Vec<u8> {
        let mut d = Vec::new();
        let w: [u32; 4] = if vmu { [F_STORAGE | F_LCD | F_CLOCK, 0x403F_7E7E, 0x0010_0500, 0x0041_0F00] } else { [F_CONTROLLER, 0xFE06_0F00, 0, 0] };
        for v in w {
            d.extend_from_slice(&v.to_le_bytes());
        }
        d.push(0xFF);
        d.push(0);
        d.extend(text(if vmu { "Visual Memory" } else { "Dreamcast Controller" }, 30));
        d.extend(text("Produced By or Under License From SEGA ENTERPRISES,LTD.", 60));
        let (a, b): (u16, u16) = if vmu { (0x007C, 0x0082) } else { (0x01AE, 0x01F4) };
        d.extend_from_slice(&a.to_le_bytes());
        d.extend_from_slice(&b.to_le_bytes());
        d
    }

    /// Trame reçue (en-tête et données) ; rend la réponse, ou None si rien n'est branché.
    pub fn frame(&mut self, port: u32, header: u32, data: &[u32]) -> Option<Vec<u32>> {
        let (cmd, dst) = (header & 255, header >> 8 & 255);
        // Port A seulement ; unité principale (bit 5) ou première extension (bit 0).
        if port != 0 || !(dst & 0x20 != 0 || dst & 0x3F == 0x01) {
            return None;
        }
        let vmu = dst & 0x20 == 0;
        if self.log {
            println!("[maple] {:08x} {:08x?}", header, &data[..data.len().min(4)]);
        }
        let func = data.first().copied().unwrap_or(0);
        let mut out: Vec<u8> = Vec::new();
        let code: u32 = match cmd {
            1 | 2 => {
                out = Self::info(vmu);
                if cmd == 2 {
                    out.extend(text("Version 1.000,1998/05/11,315-6211-AB   ,Analog Module : The 4th Edition.5/8  +DF", 80));
                    6
                } else {
                    5
                }
            }
            3 | 4 => 7,
            9 => {
                if !vmu && func == F_CONTROLLER {
                    out.extend_from_slice(&F_CONTROLLER.to_le_bytes());
                    let p = self.pad;
                    out.extend_from_slice(&(!p.buttons).to_le_bytes());
                    out.extend_from_slice(&[p.rt, p.lt, p.x, p.y, 0x80, 0x80]);
                    8
                } else if vmu && func == F_CLOCK {
                    out.extend_from_slice(&F_CLOCK.to_le_bytes());
                    out.extend_from_slice(&[0xFF; 4]);
                    8
                } else {
                    0xFE
                }
            }
            10 if vmu && func == F_STORAGE => {
                out.extend_from_slice(&F_STORAGE.to_le_bytes());
                let r = 255 * 512 + 0x40;
                out.extend_from_slice(&self.vmu[r..r + 24].to_vec());
                8
            }
            10 if vmu && func == F_LCD => {
                out.extend_from_slice(&F_LCD.to_le_bytes());
                // 48 × 32, un bit par point.
                out.extend_from_slice(&[0x2F, 0x1F, 0x10, 0x02]);
                8
            }
            11 if vmu && func == F_STORAGE => {
                let loc = data.get(1).copied().unwrap_or(0);
                let block = ((loc >> 16 & 255) << 8 | loc >> 24) as usize & 255;
                out.extend_from_slice(&F_STORAGE.to_le_bytes());
                out.extend_from_slice(&loc.to_le_bytes());
                out.extend_from_slice(&self.vmu[block * 512..block * 512 + 512]);
                8
            }
            11 if vmu && func == F_CLOCK => {
                out.extend_from_slice(&F_CLOCK.to_le_bytes());
                out.extend_from_slice(&[0xD1, 0x07, 1, 1, 0, 0, 0, 0]);
                8
            }
            12 if vmu && func == F_STORAGE => {
                let loc = data.get(1).copied().unwrap_or(0);
                let block = ((loc >> 16 & 255) << 8 | loc >> 24) as usize & 255;
                let phase = (loc >> 8 & 3) as usize;
                let at = block * 512 + phase * 128;
                for (i, w) in data.iter().skip(2).enumerate() {
                    if at + 4 * i + 4 <= VMU_SIZE {
                        self.vmu[at + 4 * i..at + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
                self.dirty = true;
                7
            }
            12 | 13 | 14 if vmu => 7,
            _ => 0xFD,
        };
        // Expéditeur : l'unité principale annonce aussi ses extensions.
        let me = if vmu { 1 } else { 0x20 | (cmd != 0) as u32 };
        let n = out.len().div_ceil(4) as u32;
        let mut r = vec![code | (header >> 16 & 255) << 8 | me << 16 | n << 24];
        r.extend(out.chunks(4).map(|c| {
            let mut b = [0; 4];
            b[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(b)
        }));
        Some(r)
    }
}
