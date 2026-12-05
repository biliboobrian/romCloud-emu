//! Matériel de la GX4000 : l'ASIC (Gate Array, CRTC « type 3 », PPI, registres propres aux Amstrad Plus),
//! avancé caractère par caractère (une microseconde : 16 pixels du mode 2).
//!
//! Écrit d'après la spécification « Arnold V » du constructeur et les descriptions publiques du CPC. Choix et
//! limites : l'entrelacement (R8) est ignoré ; l'image suit les synchronisations (14 caractères après le début
//! de HSYNC, 36 lignes après celui de VSYNC), sans l'inertie d'un vrai moniteur ; les registres d'état du CRTC
//! (lectures 10 et 11) sont approchés.
use std::sync::Arc;

use super::cart::PAGE;
use super::psg::Psg;
use crate::md::z80::BusZ80;

/// Image : 48 caractères de 8 pixels (pixels du mode 1 ; ceux du mode 2 sont moyennés deux à deux), 272 lignes.
pub const W: usize = 384;
pub const H: usize = 272;
/// Coin de l'image, compté depuis les débuts de HSYNC (caractères) et de VSYNC (lignes).
const BEAM_X0: i32 = 14;
const BEAM_Y0: i32 = 36;
/// Indices de la palette : encres 0 à 15, bordure, couleurs 1 à 15 des sprites.
const BORDER: u8 = 16;

const fn c(r: u16, g: u16, b: u16) -> u16 {
    g << 8 | r << 4 | b
}
/// Couleurs du Gate Array (numéros matériels 0 à 31) dans le format de la palette de l'ASIC : trois niveaux
/// par composante (0, 6, 15).
pub const HW_COLORS: [u16; 32] = [
    c(6, 6, 6),
    c(6, 6, 6),
    c(0, 15, 6),
    c(15, 15, 6),
    c(0, 0, 6),
    c(15, 0, 6),
    c(0, 6, 6),
    c(15, 6, 6),
    c(15, 0, 6),
    c(15, 15, 6),
    c(15, 15, 0),
    c(15, 15, 15),
    c(15, 0, 0),
    c(15, 0, 15),
    c(15, 6, 0),
    c(15, 6, 15),
    c(0, 0, 6),
    c(0, 15, 6),
    c(0, 15, 0),
    c(0, 15, 15),
    c(0, 0, 0),
    c(0, 0, 15),
    c(0, 6, 0),
    c(0, 6, 15),
    c(6, 0, 6),
    c(6, 15, 6),
    c(6, 15, 0),
    c(6, 15, 15),
    c(6, 0, 0),
    c(6, 0, 15),
    c(6, 6, 0),
    c(6, 6, 15),
];

/// Séquence écrite dans le port de sélection du CRTC, après un octet non nul puis un zéro ; suivie de CD et
/// d'un octet quelconque elle ouvre les registres de l'ASIC, suivie d'autre chose elle les referme.
const UNLOCK: [u8; 13] = [0xFF, 0x77, 0xB3, 0x51, 0xA8, 0xD4, 0x62, 0x39, 0x9C, 0x46, 0x2B, 0x15, 0x8A];

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Sprite {
    pub x: i16,
    pub y: i16,
    /// Bits 3-2 : agrandissement horizontal (0 : caché, 1, 2, 4 pixels du mode 2) ; bits 1-0 : vertical.
    pub mag: u8,
}

/// Voie de son par DMA : une instruction de 16 bits lue en mémoire à chaque HSYNC.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Dma {
    pub addr: u16,
    pub prescaler: u8,
    pause: u16,
    tick: u8,
    loops: u16,
    loop_addr: u16,
}

/// Effet d'une instruction du son par DMA sur le reste du matériel.
enum DmaOp {
    Idle,
    /// LOAD : registre du générateur de son, valeur.
    Load(u8, u8),
    /// INT (demande d'interruption), STOP (arrêt de la voie).
    Control { int: bool, stop: bool },
}

impl Dma {
    /// Un HSYNC de la voie : attente en cours, ou instruction suivante lue dans `ram`.
    fn step(&mut self, ram: &[u8]) -> DmaOp {
        if self.pause > 0 {
            if self.tick == 0 {
                self.pause -= 1;
                self.tick = self.prescaler;
            } else {
                self.tick -= 1;
            }
            return DmaOp::Idle;
        }
        let a = self.addr as usize & 0xFFFE;
        let w = ram[a] as u16 | (ram[a + 1] as u16) << 8;
        self.addr = self.addr.wrapping_add(2);
        match w >> 12 & 7 {
            0 => return DmaOp::Load((w >> 8) as u8 & 15, w as u8),
            // PAUSE : n fois (diviseur + 1) lignes.
            1 => {
                self.pause = w & 0xFFF;
                self.tick = self.prescaler;
            }
            // REPEAT : compteur et début de la boucle.
            2 => {
                self.loops = w & 0xFFF;
                self.loop_addr = self.addr;
            }
            // NOP, LOOP (bit 0), INT (bit 4), STOP (bit 5).
            4 => {
                if w & 1 != 0 && self.loops > 0 {
                    self.loops -= 1;
                    self.addr = self.loop_addr;
                }
                return DmaOp::Control { int: w & 0x10 != 0, stop: w & 0x20 != 0 };
            }
            _ => {}
        }
        DmaOp::Idle
    }
}

#[derive(Clone, Default, PartialEq, Debug)]
pub struct Crtc {
    pub sel: u8,
    pub r: [u8; 18],
    pub hcc: u8,
    pub vcc: u8,
    pub ra: u8,
    adj: u8,
    in_adj: bool,
    /// Adresse du début de la rangée de caractères.
    pub ma_row: u16,
    pub hsync: bool,
    hs_cnt: u8,
    pub vsync: bool,
    vs_cnt: u8,
    pub vdisp: bool,
}

/// Balayage et compteur d'interruptions : ce qui décide du moment des interruptions de l'image, avancé
/// aussi « à blanc » pour savoir quand le processeur doit s'arrêter (`Bus::irq_distance`).
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Scan {
    pub crtc: Crtc,
    /// Compteur des 52 lignes ; HSYNC restant avant sa remise à zéro après le début de VSYNC.
    pub r52: u8,
    vs_delay: u8,
    /// Ligne de l'interruption programmable (0 : compteur des 52 lignes).
    pub pri: u8,
}

/// Ce qu'une fin de ligne a déclenché.
#[derive(Default)]
struct LineEnd {
    new_frame: bool,
    vsync_start: bool,
}

impl Scan {
    fn hs_width(&self) -> u8 {
        match self.crtc.r[3] & 15 {
            0 => 16,
            w => w,
        }
    }
    fn vs_width(&self) -> u8 {
        match self.crtc.r[3] >> 4 {
            0 => 16,
            w => w,
        }
    }
    /// Numéro de la ligne pour l'interruption programmable et la coupure d'écran : rangée, ligne de la rangée.
    fn line_id(&self) -> u8 {
        (self.crtc.vcc & 31) << 3 | (self.crtc.ra & 7)
    }

    /// Début d'un caractère : vrai si HSYNC commence.
    fn begin(&mut self) -> bool {
        let c = &mut self.crtc;
        let start = c.hcc == c.r[2] && !c.hsync;
        if start {
            c.hsync = true;
            c.hs_cnt = 0;
        }
        start
    }
    /// Interruption programmable : au début de HSYNC de sa ligne.
    fn pri_hit(&self) -> bool {
        self.pri != 0 && self.line_id() == self.pri && !self.crtc.in_adj
    }
    /// Fin d'un caractère : Some si HSYNC se termine, vrai si le compteur demande une interruption.
    fn hsync_tick(&mut self) -> Option<bool> {
        if !self.crtc.hsync {
            return None;
        }
        self.crtc.hs_cnt += 1;
        if self.crtc.hs_cnt < self.hs_width() {
            return None;
        }
        self.crtc.hsync = false;
        let mut irq = false;
        self.r52 += 1;
        if self.vs_delay > 0 {
            self.vs_delay -= 1;
            if self.vs_delay == 0 {
                // Deux HSYNC après le début de VSYNC : compteur remis à zéro, interruption s'il avait dépassé 32.
                irq = self.r52 >= 32;
                self.r52 = 0;
            }
        } else if self.r52 >= 52 {
            self.r52 = 0;
            irq = true;
        }
        Some(irq && self.pri == 0)
    }
    /// Caractère suivant ; Some à la fin d'une ligne. `split` : ligne et adresse de la coupure d'écran.
    fn advance(&mut self, split: (u8, u16)) -> Option<LineEnd> {
        if self.crtc.hcc != self.crtc.r[0] {
            self.crtc.hcc = self.crtc.hcc.wrapping_add(1);
            return None;
        }
        let split_here = split.0 != 0 && self.line_id() == split.0;
        let vs_width = self.vs_width();
        let c = &mut self.crtc;
        c.hcc = 0;
        let mut end = LineEnd::default();
        if c.in_adj {
            c.adj += 1;
            c.ra = (c.ra + 1) & 31;
            end.new_frame = c.adj >= c.r[5] & 31;
        } else if c.ra == c.r[9] & 31 {
            c.ra = 0;
            c.ma_row = (c.ma_row + c.r[1] as u16) & 0x3FFF;
            if c.vcc == c.r[4] & 127 {
                if c.r[5] & 31 != 0 {
                    c.in_adj = true;
                    c.adj = 0;
                    c.vcc = (c.vcc + 1) & 127;
                } else {
                    end.new_frame = true;
                }
            } else {
                c.vcc = (c.vcc + 1) & 127;
            }
        } else {
            c.ra = (c.ra + 1) & 31;
        }
        if end.new_frame {
            c.vcc = 0;
            c.ra = 0;
            c.in_adj = false;
            c.ma_row = (c.r[12] as u16 & 0x3F) << 8 | c.r[13] as u16;
            c.vdisp = true;
        } else if split_here {
            // Coupure : la ligne qui suit celle du registre repart de la seconde adresse.
            c.ma_row = split.1;
        }
        if c.vcc == c.r[6] & 127 {
            c.vdisp = false;
        }
        if c.vsync {
            c.vs_cnt += 1;
            if c.vs_cnt >= vs_width {
                c.vsync = false;
            }
        } else if c.vcc == c.r[7] & 127 && c.ra == 0 && !c.in_adj {
            c.vsync = true;
            c.vs_cnt = 0;
            self.vs_delay = 2;
            end.vsync_start = true;
        }
        Some(end)
    }
}

pub enum Area {
    Ram,
    /// Page de la cartouche.
    Rom(usize),
    /// Registres de l'ASIC (4000-7FFF).
    Asic,
}

#[derive(Clone)]
pub struct Bus {
    pub cart: Arc<Vec<u8>>,
    pub ram: Vec<u8>,
    // --- Gate Array ---
    pen: u8,
    pub mode: u8,
    mode_next: u8,
    /// Bits 2 et 3 : ROM basse, ROM haute débranchées.
    pub rom_off: u8,
    /// Second registre de configuration : bits 4-3, place de la ROM basse et registres ; bits 2-0, sa page.
    pub rmr2: u8,
    pub rom_sel: u8,
    pub scan: Scan,
    pub raster_irq: bool,
    pub unlocked: bool,
    lock_pos: u8,
    // --- ASIC ---
    pub sprite_data: Vec<u8>,
    pub sprites: [Sprite; 16],
    pub palette: [u16; 32],
    rgb: [u32; 32],
    pub splt: u8,
    pub ssa: u16,
    pub sscr: u8,
    pub ivr: u8,
    /// Bit 7 : dernière interruption acquittée venue de l'image ; 6-4 : voies 0-2 en attente ; 2-0 : en marche.
    pub dcsr: u8,
    pub dma: [Dma; 3],
    /// Ligne depuis le haut de l'affichage (ordonnée des sprites).
    line_no: i32,
    /// Sprites de la ligne : numéro, rangée de points, décalage de l'agrandissement horizontal.
    active: [(u8, u8, u8); 16],
    n_active: usize,
    spr_dirty: bool,
    /// Pixels du caractère précédent (défilement fin horizontal).
    prev: [u8; 16],
    // --- PPI, clavier ---
    ppi: [u8; 3],
    ppi_ctrl: u8,
    pub psg: Psg,
    pub keys: [u8; 10],
    // --- Temps (microsecondes) ---
    /// Début du bloc en cours, et moment de l'accès en cours dans ce bloc.
    pub clock: u64,
    pub at: u32,
    /// Caractères déjà dessinés.
    pub done: u64,
    // --- Faisceau ---
    bx: i32,
    by: i32,
    pub frame: Vec<u32>,
    pub frame_done: bool,
    /// Pagination changée : les tables d'accès directs sont à refaire.
    pub remap: bool,
}

impl Bus {
    pub fn new(cart: Vec<u8>) -> Bus {
        let mut b = Bus {
            cart: Arc::new(cart),
            ram: vec![0; 0x10000],
            pen: 0,
            mode: 1,
            mode_next: 1,
            rom_off: 0,
            rmr2: 0,
            rom_sel: 0,
            scan: Scan::default(),
            raster_irq: false,
            unlocked: false,
            lock_pos: 0,
            sprite_data: vec![0; 0x1000],
            sprites: [Sprite::default(); 16],
            palette: [0; 32],
            rgb: [0xFF00_0000; 32],
            splt: 0,
            ssa: 0,
            sscr: 0,
            ivr: 1,
            dcsr: 0,
            dma: [Dma::default(); 3],
            line_no: 0,
            active: [(0, 0, 0); 16],
            n_active: 0,
            spr_dirty: true,
            prev: [BORDER; 16],
            ppi: [0; 3],
            ppi_ctrl: 0x9B,
            psg: Psg::default(),
            keys: [0xFF; 10],
            clock: 0,
            at: 0,
            done: 0,
            bx: 0,
            by: 0,
            frame: vec![0xFF00_0000; W * H],
            frame_done: false,
            remap: true,
        };
        // Sans programme : un écran ordinaire (63 µs par ligne, 312 lignes), pour que le temps avance.
        b.scan.crtc.r[..10].copy_from_slice(&[63, 40, 46, 0x8E, 38, 0, 25, 30, 0, 7]);
        b
    }

    // --- Pagination ---

    pub fn upper_page(&self) -> usize {
        match self.rom_sel {
            v @ 0x80.. => v as usize & 0x1F,
            7 => 3,
            _ => 1,
        }
    }

    pub fn area(&self, a: u16) -> Area {
        let quarter = a >> 14;
        let place = (self.rmr2 >> 3) & 3;
        if quarter == 1 && place == 3 {
            return Area::Asic;
        }
        let low_at = if place == 3 { 0 } else { place as u16 };
        if self.rom_off & 4 == 0 && quarter == low_at {
            return Area::Rom(self.rmr2 as usize & 7);
        }
        if self.rom_off & 8 == 0 && quarter == 3 {
            return Area::Rom(self.upper_page());
        }
        Area::Ram
    }

    /// Position dans la cartouche de l'adresse `a` de la page `page`.
    pub fn rom_at(&self, page: usize, a: u16) -> usize {
        (page * PAGE + (a as usize & (PAGE - 1))) & (self.cart.len() - 1)
    }

    /// Octet vu par le processeur, sans effet sur le matériel.
    pub fn byte(&self, a: u16) -> u8 {
        match self.area(a) {
            Area::Ram => self.ram[a as usize],
            Area::Rom(p) => self.cart[self.rom_at(p, a)],
            Area::Asic => self.asic_read(a),
        }
    }

    // --- Temps ---

    fn now(&self) -> u64 {
        self.clock + self.at as u64
    }

    /// Dessine les caractères d'avant la microseconde `t`.
    pub fn sync(&mut self, t: u64) {
        while self.done < t {
            self.tick();
            self.done += 1;
        }
    }

    pub fn irq(&self) -> bool {
        self.raster_irq || self.dcsr & 0x70 != 0
    }

    /// Acquittement : rend l'octet placé sur le bus (vecteur du mode 2). L'image d'abord, puis les voies de
    /// son 2, 1 et 0.
    pub fn int_ack(&mut self) -> u8 {
        let source = if self.raster_irq {
            self.raster_irq = false;
            self.scan.r52 &= 0x1F;
            self.dcsr |= 0x80;
            6
        } else {
            self.dcsr &= 0x7F;
            let Some(ch) = (0..3).rev().find(|ch| self.dcsr & (0x40 >> ch) != 0) else { return self.ivr & 0xF8 | 4 };
            // Bit 0 du registre du vecteur à 0 : l'acquittement efface la demande.
            if self.ivr & 1 == 0 {
                self.dcsr &= !(0x40 >> ch);
            }
            [4, 2, 0][ch]
        };
        self.ivr & 0xF8 | source
    }

    // --- Balayage ---

    /// Un caractère (une microseconde).
    fn tick(&mut self) {
        if self.scan.begin() {
            // Moniteur : retour du faisceau, s'il a parcouru assez de la ligne.
            if self.bx >= 32 {
                self.bx = 0;
                self.by += 1;
            }
            self.raster_irq |= self.scan.pri_hit();
            for ch in 0..3 {
                if self.dcsr & (1 << ch) != 0 {
                    self.dma_step(ch);
                }
            }
        }
        self.draw();
        if let Some(irq) = self.scan.hsync_tick() {
            self.mode = self.mode_next;
            self.raster_irq |= irq;
        }
        let Some(end) = self.scan.advance((self.splt, self.ssa)) else { return };
        // Moniteur sans HSYNC : il revient de lui-même.
        if self.bx >= 80 {
            self.bx = 0;
            self.by += 1;
        }
        // VSYNC : retour en haut, s'il a parcouru assez de l'image (ou de lui-même, bien après).
        if (end.vsync_start && self.by > 200) || self.by >= 340 {
            self.by = 0;
            self.frame_done = true;
        }
        self.line_no = if end.new_frame { 0 } else { self.line_no + 1 };
        self.spr_dirty = true;
    }

    /// Microsecondes, depuis le dernier caractère dessiné, après lesquelles une interruption a pu naître :
    /// le processeur doit s'arrêter à la première instruction qui les dépasse. Le balayage et les voies de son
    /// par DMA sont avancés à blanc, `horizon` caractères au plus. (Limite : une instruction de DMA réécrite
    /// par le programme moins de `horizon` microsecondes avant d'être lue n'est pas revue.)
    pub fn irq_distance(&self, horizon: u32) -> u32 {
        let (mut s, mut dma, mut on) = (self.scan.clone(), self.dma, self.dcsr & 7);
        for d in 0..horizon {
            if s.begin() {
                let mut irq = s.pri_hit();
                for ch in 0..3 {
                    if on & (1 << ch) != 0 {
                        if let DmaOp::Control { int, stop } = dma[ch].step(&self.ram) {
                            irq |= int;
                            if stop {
                                on &= !(1 << ch);
                            }
                        }
                    }
                }
                if irq {
                    return d + 1;
                }
            }
            if s.hsync_tick() == Some(true) {
                return d + 1;
            }
            s.advance((self.splt, self.ssa));
        }
        horizon
    }

    // --- Image ---

    fn find_sprites(&mut self) {
        self.spr_dirty = false;
        self.n_active = 0;
        for (s, sp) in self.sprites.iter().enumerate() {
            let (mx, my) = ((sp.mag >> 2) & 3, sp.mag & 3);
            if mx == 0 || my == 0 {
                continue;
            }
            let dy = self.line_no - sp.y as i32;
            if dy >= 0 && dy < 16 << (my - 1) {
                self.active[self.n_active] = (s as u8, (dy >> (my - 1)) as u8, mx - 1);
                self.n_active += 1;
            }
        }
    }

    /// Les 8 pixels de l'octet `v` dans le mode `mode`, en pixels du mode 2.
    fn decode(mode: u8, v: u8, out: &mut [u8]) {
        let bit = |n: u8| (v >> n) & 1;
        match mode & 3 {
            0 => {
                let left = bit(7) | bit(3) << 1 | bit(5) << 2 | bit(1) << 3;
                let right = bit(6) | bit(2) << 1 | bit(4) << 2 | bit(0) << 3;
                out[..4].fill(left);
                out[4..8].fill(right);
            }
            1 => {
                for k in 0..4 {
                    let p = bit(7 - k) | bit(3 - k) << 1;
                    out[2 * k as usize..2 * k as usize + 2].fill(p);
                }
            }
            2 => {
                for k in 0..8 {
                    out[k as usize] = bit(7 - k);
                }
            }
            _ => {
                out[..4].fill(bit(7) | bit(3) << 1);
                out[4..8].fill(bit(6) | bit(2) << 1);
            }
        }
    }

    fn draw(&mut self) {
        let (x, y) = (self.bx - BEAM_X0, self.by - BEAM_Y0);
        self.bx += 1;
        if self.spr_dirty {
            self.find_sprites();
        }
        let c = &self.scan.crtc;
        let shown = c.vdisp && c.hcc < c.r[1];
        let mut pens = [BORDER; 16];
        if shown {
            // Défilement fin vertical : lignes prises plus bas, dans la rangée suivante au-delà de la huitième.
            let mut ra = c.ra as u16 + (self.sscr as u16 >> 4 & 7);
            let mut ma = c.ma_row;
            if ra > 7 && self.sscr & 0x70 != 0 {
                ra -= 8;
                ma += c.r[1] as u16;
            }
            let ma = (ma + c.hcc as u16) & 0x3FFF;
            let addr = ((ma & 0x3000) << 2 | (ra & 7) << 11 | (ma & 0x3FF) << 1) as usize;
            let mut cur = [0u8; 16];
            Self::decode(self.mode, self.ram[addr], &mut cur[..8]);
            Self::decode(self.mode, self.ram[addr | 1], &mut cur[8..]);
            // Défilement fin horizontal : pixels retardés (la fin de la ligne est perdue).
            let d = self.sscr as usize & 15;
            for i in 0..16 {
                pens[i] = if i < d { self.prev[16 - d + i] } else { cur[i - d] };
            }
            self.prev = cur;
            let hx = c.hcc as i32 * 16;
            // Du moins prioritaire au plus prioritaire (le sprite 0 passe devant).
            for k in (0..self.n_active).rev() {
                let (s, row, shift) = self.active[k];
                let from = hx - self.sprites[s as usize].x as i32;
                if from >= 16 << shift || from + 16 <= 0 {
                    continue;
                }
                let line = &self.sprite_data[s as usize * 256 + row as usize * 16..][..16];
                for (i, pen) in pens.iter_mut().enumerate() {
                    let k = from + i as i32;
                    if k >= 0 && k >> shift < 16 {
                        let p = line[(k >> shift) as usize] & 15;
                        if p != 0 {
                            *pen = BORDER + p;
                        }
                    }
                }
            }
            // Bordure étendue sur le premier caractère (cache ce que le défilement y laisse).
            if self.sscr & 0x80 != 0 && c.hcc == 0 {
                pens = [BORDER; 16];
            }
        } else {
            self.prev = [BORDER; 16];
        }
        if !(0..48).contains(&x) || !(0..H as i32).contains(&y) || self.frame.is_empty() {
            return;
        }
        let out = &mut self.frame[y as usize * W + x as usize * 8..][..8];
        if c.hsync || c.vsync {
            out.fill(0xFF00_0000);
            return;
        }
        for (i, o) in out.iter_mut().enumerate() {
            let (a, b) = (self.rgb[pens[2 * i] as usize], self.rgb[pens[2 * i + 1] as usize]);
            *o = ((a & 0xFEFE_FEFE) >> 1) + ((b & 0xFEFE_FEFE) >> 1) + (a & b & 0x0101_0101);
        }
    }

    fn set_color(&mut self, i: usize, v: u16) {
        self.palette[i] = v & 0xFFF;
        let (r, g, b) = ((v >> 4 & 15) as u32 * 17, (v >> 8 & 15) as u32 * 17, (v & 15) as u32 * 17);
        self.rgb[i] = 0xFF00_0000 | b << 16 | g << 8 | r;
    }

    // --- Son par DMA ---

    fn dma_step(&mut self, ch: usize) {
        match self.dma[ch].step(&self.ram) {
            DmaOp::Idle => {}
            DmaOp::Load(r, v) => {
                let t = self.done;
                self.psg.run_to(t);
                self.psg.write(r, v);
            }
            DmaOp::Control { int, stop } => {
                if int {
                    self.dcsr |= 0x40 >> ch;
                }
                if stop {
                    self.dcsr &= !(1 << ch);
                }
            }
        }
    }

    // --- Registres de l'ASIC (4000-7FFF) ---

    pub fn asic_read(&self, a: u16) -> u8 {
        match a {
            0x4000..=0x4FFF => self.sprite_data[a as usize & 0xFFF] & 15,
            0x6000..=0x607F => {
                let s = &self.sprites[(a as usize >> 3) & 15];
                match a & 3 {
                    0 => s.x as u8,
                    1 => (s.x >> 8) as u8,
                    2 => s.y as u8,
                    _ => (s.y >> 8) as u8,
                }
            }
            0x6400..=0x643F => {
                let v = self.palette[(a as usize >> 1) & 31];
                if a & 1 == 0 {
                    v as u8
                } else {
                    (v >> 8) as u8
                }
            }
            // Entrées analogiques, rien de branché.
            0x6808..=0x680F => [0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x00, 0x3F, 0x00][a as usize & 7],
            0x6C00..=0x6C0F => self.dcsr,
            _ => 0xB0,
        }
    }

    pub fn asic_write(&mut self, a: u16, v: u8) {
        match a {
            0x4000..=0x4FFF => self.sprite_data[a as usize & 0xFFF] = v & 15,
            0x6000..=0x607F => {
                let s = &mut self.sprites[(a as usize >> 3) & 15];
                match a & 7 {
                    0 => s.x = (s.x as u16 & 0xFF00 | v as u16) as i16,
                    // Abscisse de -256 à 767, ordonnée de -256 à 255 : le poids fort se relit étendu.
                    1 => s.x = (s.x as u16 & 0xFF | if v & 3 == 3 { 0xFF00 } else { (v as u16 & 3) << 8 }) as i16,
                    2 => s.y = (s.y as u16 & 0xFF00 | v as u16) as i16,
                    3 => s.y = (s.y as u16 & 0xFF | if v & 1 != 0 { 0xFF00 } else { 0 }) as i16,
                    _ => s.mag = v & 15,
                }
                self.spr_dirty = true;
            }
            0x6400..=0x643F => {
                let i = (a as usize >> 1) & 31;
                let old = self.palette[i];
                self.set_color(i, if a & 1 == 0 { old & 0xF00 | v as u16 } else { old & 0xFF | (v as u16 & 15) << 8 });
            }
            0x6800 => self.scan.pri = v,
            0x6801 => self.splt = v,
            0x6802 => self.ssa = self.ssa & 0xFF | (v as u16 & 0x3F) << 8,
            0x6803 => self.ssa = self.ssa & 0x3F00 | v as u16,
            0x6804 => self.sscr = v,
            0x6805 => self.ivr = v,
            0x6C00..=0x6C0B => {
                let d = &mut self.dma[(a as usize >> 2) & 3];
                match a & 3 {
                    0 => d.addr = d.addr & 0xFF00 | (v as u16 & 0xFE),
                    1 => d.addr = d.addr & 0xFF | (v as u16) << 8,
                    2 => d.prescaler = v,
                    _ => {}
                }
            }
            // Marche des voies ; un 1 dans les bits 6-4 efface la demande d'interruption de la voie.
            0x6C0F => self.dcsr = (self.dcsr & 0xF0 & !(v & 0x70)) | (v & 7),
            _ => {}
        }
    }

    // --- Ports ---

    fn unlock_feed(&mut self, v: u8) {
        let resync = |v: u8| if v == 0 { 2 } else { 1 };
        self.lock_pos = match self.lock_pos {
            0 => (v != 0) as u8,
            1 => resync(v),
            p @ 2..=14 => {
                if v == UNLOCK[p as usize - 2] {
                    p + 1
                } else {
                    resync(v)
                }
            }
            15 => {
                if v == 0xCD {
                    16
                } else {
                    self.unlocked = false;
                    resync(v)
                }
            }
            _ => {
                self.unlocked = true;
                (v != 0) as u8
            }
        };
    }

    fn ga_write(&mut self, v: u8) {
        match v >> 6 {
            0 => self.pen = v & 0x1F,
            1 => {
                let i = if self.pen & 0x10 != 0 { BORDER as usize } else { self.pen as usize & 15 };
                self.set_color(i, HW_COLORS[v as usize & 31]);
            }
            2 if v & 0x20 != 0 && self.unlocked => {
                self.rmr2 = v & 0x1F;
                self.remap = true;
            }
            2 => {
                self.mode_next = v & 3;
                self.rom_off = v & 0x0C;
                if v & 0x10 != 0 {
                    self.scan.r52 = 0;
                    self.raster_irq = false;
                }
                self.remap = true;
            }
            // Mémoire étendue : la console n'a que 64 Ko.
            _ => {}
        }
    }

    fn crtc_write(&mut self, v: u8) {
        const MASK: [u8; 16] = [0xFF, 0xFF, 0xFF, 0xFF, 0x7F, 0x1F, 0x7F, 0x7F, 0xFF, 0x1F, 0x7F, 0x1F, 0x3F, 0xFF, 0x3F, 0xFF];
        if let Some(m) = MASK.get(self.scan.crtc.sel as usize) {
            self.scan.crtc.r[self.scan.crtc.sel as usize] = v & m;
        }
    }

    /// Lecture (ports BE et BF) : les registres 8 à 15 seulement, les deux premiers remplacés par le crayon
    /// optique et les registres 10 et 11 par l'état du balayage (approché).
    fn crtc_read(&self) -> u8 {
        let c = &self.scan.crtc;
        match c.sel & 7 {
            0 | 1 => 0,
            2 => {
                let hsync_end = c.r[2].wrapping_add(self.scan.hs_width());
                (c.hcc == c.r[0]) as u8
                    | ((c.hcc == c.r[0] / 2) as u8) << 1
                    | ((c.hcc != c.r[1]) as u8) << 2
                    | ((c.hcc != c.r[2]) as u8) << 3
                    | ((c.hcc != hsync_end) as u8) << 4
                    | ((c.ra != c.r[9]) as u8) << 5
                    | 0xC0
            }
            3 => ((c.ra != c.r[9]) as u8) << 7 | (c.vsync as u8) << 5 | 0x5F,
            n => c.r[8 + n as usize],
        }
    }

    fn psg_bus(&mut self) {
        match self.ppi[2] >> 6 {
            3 => self.psg.sel = self.ppi[0],
            2 => {
                let t = self.now();
                self.psg.run_to(t);
                self.psg.write(self.psg.sel, self.ppi[0]);
            }
            _ => {}
        }
    }

    fn ppi_write(&mut self, port: u16, v: u8) {
        let before = self.ppi[2] >> 6;
        match port {
            0 => {
                self.ppi[0] = v;
                if before == 2 {
                    self.psg_bus();
                }
                return;
            }
            1 => {
                self.ppi[1] = v;
                return;
            }
            2 => self.ppi[2] = v,
            _ if v & 0x80 != 0 => {
                self.ppi_ctrl = v;
                self.ppi = [0; 3];
            }
            _ => {
                let bit = 1 << (v >> 1 & 7);
                self.ppi[2] = if v & 1 != 0 { self.ppi[2] | bit } else { self.ppi[2] & !bit };
            }
        }
        if self.ppi[2] >> 6 != before {
            self.psg_bus();
        }
    }

    fn ppi_read(&self, port: u16) -> u8 {
        match port {
            0 if self.ppi_ctrl & 0x10 == 0 => self.ppi[0],
            0 if self.ppi[2] >> 6 != 1 => 0xFF,
            // Registre 14 du générateur de son : ligne du clavier (manettes, PAUSE).
            0 if self.psg.sel == 14 => self.keys.get(self.ppi[2] as usize & 15).copied().unwrap_or(0xFF),
            0 => self.psg.read(self.psg.sel),
            // VSYNC ; constructeur Amstrad, 50 Hz, rien de branché.
            1 => 0x7E | self.scan.crtc.vsync as u8,
            2 => self.ppi[2],
            _ => 0xFF,
        }
    }

    /// Essais : première différence avec `o` (état que le processeur peut modifier).
    pub fn differs(&self, o: &Bus) -> Option<String> {
        let checks: [(&str, bool); 12] = [
            ("mémoire", self.ram != o.ram),
            ("sprites", self.sprite_data != o.sprite_data || self.sprites != o.sprites),
            ("palette", self.palette != o.palette),
            ("pagination", (self.rom_off, self.rmr2, self.rom_sel, self.unlocked, self.lock_pos) != (o.rom_off, o.rmr2, o.rom_sel, o.unlocked, o.lock_pos)),
            ("Gate Array", (self.pen, self.mode, self.mode_next, self.raster_irq) != (o.pen, o.mode, o.mode_next, o.raster_irq)),
            ("registres de l'ASIC", (self.splt, self.ssa, self.sscr, self.ivr, self.dcsr) != (o.splt, o.ssa, o.sscr, o.ivr, o.dcsr)),
            ("DMA", self.dma != o.dma),
            ("balayage", self.scan != o.scan),
            ("PPI", (self.ppi, self.ppi_ctrl, self.psg.sel) != (o.ppi, o.ppi_ctrl, o.psg.sel)),
            ("son", (0..16).any(|r| self.psg.read(r) != o.psg.read(r)) || self.psg.out != o.psg.out),
            ("temps", self.done != o.done),
            ("faisceau", (self.bx, self.by) != (o.bx, o.by)),
        ];
        checks.iter().find(|c| c.1).map(|c| c.0.to_string())
    }
}

#[cfg(test)]
#[path = "hw_tests.rs"]
mod tests;

impl BusZ80 for Bus {
    fn read(&mut self, a: u16) -> u8 {
        match self.area(a) {
            Area::Ram => self.ram[a as usize],
            Area::Rom(p) => self.cart[self.rom_at(p, a)],
            Area::Asic => {
                let t = self.now();
                self.sync(t);
                self.asic_read(a)
            }
        }
    }
    fn write(&mut self, a: u16, v: u8) {
        if let Area::Asic = self.area(a) {
            let t = self.now();
            self.sync(t);
            self.asic_write(a, v);
        } else {
            self.ram[a as usize] = v;
        }
    }
    fn port_in(&mut self, p: u16) -> u8 {
        let t = self.now();
        self.sync(t);
        let mut v = 0xFF;
        if p & 0x4000 == 0 && p & 0x0200 != 0 {
            v &= self.crtc_read();
        }
        if p & 0x0800 == 0 {
            v &= self.ppi_read(p >> 8 & 3);
        }
        v
    }
    fn port_out(&mut self, p: u16, v: u8) {
        let t = self.now();
        self.sync(t);
        if p & 0xC000 == 0x4000 {
            self.ga_write(v);
        }
        if p & 0x4000 == 0 {
            match p >> 8 & 3 {
                0 => {
                    self.scan.crtc.sel = v & 31;
                    self.unlock_feed(v);
                }
                1 => self.crtc_write(v),
                _ => {}
            }
        }
        if p & 0x2000 == 0 {
            self.rom_sel = v;
            self.remap = true;
        }
        if p & 0x0800 == 0 {
            self.ppi_write(p >> 8 & 3, v);
        }
    }
}
