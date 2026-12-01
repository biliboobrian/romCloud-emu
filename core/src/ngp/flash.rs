//! Mémoire flash de la cartouche (commandes AMD) : lecture, identification, programmation, effacement,
//! protection. C'est aussi la sauvegarde : seuls les blocs qui s'écartent du jeu d'origine sont gardés.

pub const SIZE: usize = 0x20_0000;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Read,
    Id,
    Program,
    /// Une lecture rend FF (fin d'effacement), puis retour à la lecture.
    Done,
}

/// Une puce (la cartouche de 32 Mbits en a deux).
#[derive(Clone)]
pub struct Chip {
    pub data: Vec<u8>,
    original: Vec<u8>,
    size: usize,
    device: u8,
    mode: Mode,
    step: u32,
    blocks: Vec<(usize, usize)>,
    protected: Vec<bool>,
    pub modified: Vec<bool>,
}

impl Chip {
    /// Puce de la plus petite taille qui contient le jeu ; absente si `rom` est vide.
    pub fn new(rom: &[u8]) -> Chip {
        let (size, device) = match rom.len() {
            0 => (0, 0),
            n if n <= 0x8_0000 => (0x8_0000, 0xAB),
            n if n <= 0x10_0000 => (0x10_0000, 0x2C),
            _ => (SIZE, 0x2F),
        };
        let mut data = vec![0xFF; SIZE + 4];
        data[..rom.len()].copy_from_slice(rom);
        let mut blocks = Vec::new();
        if size > 0 {
            for b in 0..size / 0x1_0000 - 1 {
                blocks.push((b * 0x1_0000, 0x1_0000));
            }
            blocks.extend([(size - 0x1_0000, 0x8000), (size - 0x8000, 0x2000), (size - 0x6000, 0x2000), (size - 0x4000, 0x4000)]);
        }
        let n = blocks.len();
        Chip { original: data.clone(), data, size, device, mode: Mode::Read, step: 0, blocks, protected: vec![false; n], modified: vec![false; n] }
    }
    pub fn present(&self) -> bool {
        self.size > 0
    }
    /// Code de taille du BIOS (6C58) : 0 rien, 1 4 Mbits, 2 8 Mbits, 3 16 Mbits.
    pub fn size_code(&self) -> u8 {
        [0, 1, 2, 3][match self.size {
            0 => 0,
            0x8_0000 => 1,
            0x10_0000 => 2,
            _ => 3,
        }]
    }
    /// Contenu lisible directement.
    pub fn plain(&self) -> bool {
        self.mode == Mode::Read || self.mode == Mode::Program
    }
    pub fn read(&mut self, a: usize) -> u8 {
        match self.mode {
            Mode::Read | Mode::Program => self.data[a],
            Mode::Id => match a & 0x3FFF {
                0 => 0x98,
                1 => self.device,
                2 => 0x02,
                3 => 0x80,
                _ => 0xFF,
            },
            Mode::Done => {
                self.mode = Mode::Read;
                self.step = 0;
                0xFF
            }
        }
    }
    pub fn block_of(&self, a: usize) -> Option<usize> {
        self.blocks.iter().position(|&(o, n)| a >= o && a < o + n)
    }
    /// Programme un octet : les bits ne passent que de 1 à 0. Vrai si le contenu change.
    pub fn program(&mut self, a: usize, v: u8) -> bool {
        let Some(b) = self.block_of(a) else { return false };
        if self.protected[b] || self.data[a] & v == self.data[a] {
            return false;
        }
        self.data[a] &= v;
        self.modified[b] = true;
        true
    }
    pub fn erase(&mut self, b: usize) -> bool {
        if b >= self.blocks.len() || self.protected[b] {
            return false;
        }
        let (o, n) = self.blocks[b];
        let change = self.data[o..o + n].iter().any(|&v| v != 0xFF);
        self.data[o..o + n].fill(0xFF);
        self.modified[b] |= change;
        change
    }
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }
    pub fn protect(&mut self, b: usize) {
        if let Some(p) = self.protected.get_mut(b) {
            *p = true;
        }
    }
    /// Écriture d'un octet (commande ou donnée) ; vrai si le contenu a changé.
    pub fn write(&mut self, a: usize, v: u8) -> bool {
        if !self.present() {
            return false;
        }
        if self.mode == Mode::Program {
            self.mode = Mode::Read;
            self.step = 0;
            return self.program(a, v);
        }
        let c = a & 0x7FFF;
        let mut change = false;
        (self.step, self.mode) = match (self.step, c, v) {
            (_, _, 0xF0) => (0, Mode::Read),
            (0, 0x5555, 0xAA) => (1, self.mode),
            (1, 0x2AAA, 0x55) => (2, self.mode),
            (2, 0x5555, 0x80 | 0x9A) => (3, self.mode),
            (2, 0x5555, 0x90) => (0, Mode::Id),
            (2, 0x5555, 0xA0) => (0, Mode::Program),
            (3, 0x5555, 0xAA) => (4, self.mode),
            (4, 0x2AAA, 0x55) => (5, self.mode),
            (5, 0x5555, 0x10) => {
                for b in 0..self.blocks.len() {
                    change |= self.erase(b);
                }
                (0, Mode::Done)
            }
            (5, _, 0x30) => {
                if let Some(b) = self.block_of(a) {
                    change = self.erase(b);
                }
                (0, Mode::Done)
            }
            (5, _, 0x9A) => {
                if let Some(b) = self.block_of(a) {
                    self.protect(b);
                }
                (0, Mode::Read)
            }
            _ => (0, Mode::Read),
        };
        change
    }
    /// Blocs qui s'écartent du jeu : (position, longueur, octets) à la suite.
    pub fn save(&self, card: u32, out: &mut Vec<u8>) {
        for (i, &(o, n)) in self.blocks.iter().enumerate() {
            if self.modified[i] && self.data[o..o + n] != self.original[o..o + n] {
                out.extend((card * SIZE as u32 + o as u32).to_le_bytes());
                out.extend((n as u32).to_le_bytes());
                out.extend(&self.data[o..o + n]);
            }
        }
    }
    pub fn load(&mut self, o: usize, bytes: &[u8]) {
        if let Some(b) = self.blocks.iter().position(|&(x, n)| x == o && n == bytes.len()) {
            self.data[o..o + bytes.len()].copy_from_slice(bytes);
            self.modified[b] = true;
        }
    }
    /// Bloc jamais modifié : son code est celui du jeu. Rend aussi sa fin.
    pub fn constant(&self, a: usize) -> (bool, usize) {
        match self.block_of(a) {
            Some(b) => (!self.modified[b], self.blocks[b].0 + self.blocks[b].1),
            None => (true, SIZE),
        }
    }
}
