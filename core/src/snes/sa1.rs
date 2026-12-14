//! Puce SA-1 : second 65816 à 10,74 MHz (recompilé comme le premier, voir mod.rs), mémoire I-RAM de
//! 2 Kio, mémoire BW-RAM (celle de la sauvegarde), blocs de 1 Mio de la cartouche placés par le Super MMC,
//! messages et interruptions entre les deux processeurs, minuterie H/V, DMA et conversion de caractères,
//! arithmétique, lecture de bits à longueur variable.
//!
//! Registres 0x2200-0x22FF (écriture) et 0x2300-0x230E (lecture), vus des deux processeurs.
//!
//! Le second processeur rattrape le premier après chacun de ses blocs (mod.rs). Non reproduits : le
//! ralentissement quand les deux processeurs accèdent à la même mémoire, la priorité du DMA (bit 6 de DCNT)
//! et sa durée exacte.
use super::bus::Bus;
use super::cpu::Bus65;

#[derive(Clone, Default)]
pub struct Sa1 {
    pub iram: Vec<u8>,
    /// Pile de sauvegarde sur la cartouche (sinon la BW-RAM n'est pas gardée).
    pub battery: bool,
    /// Horloge maîtresse du second processeur, et heure jusqu'où la minuterie a compté.
    pub clock: u64,
    timer_clock: u64,
    /// Sortie de RESET : le second processeur repart du vecteur CRV.
    pub reset_pending: bool,
    pub nmi_pending: bool,
    /// Vecteur donné par un registre pendant la prise d'une interruption du second processeur.
    pub vector: Option<u16>,
    // Commandes et interruptions (CCNT, SIE, SFR côté console ; SCNT, CIE, CFR côté SA-1).
    pub ccnt: u8,
    pub sie: u8,
    pub sfr: u8,
    pub scnt: u8,
    pub cie: u8,
    pub cfr: u8,
    pub crv: u16,
    pub cnv: u16,
    pub civ: u16,
    pub snv: u16,
    pub siv: u16,
    // Minuterie : position en points (H + V × longueur de ligne).
    pub tmc: u8,
    pub hcnt: u16,
    pub vcnt: u16,
    tpos: u32,
    latch: u32,
    // Super MMC et protections.
    pub mmc: [u8; 4],
    pub bmaps: u8,
    pub bmap: u8,
    pub bbf: u8,
    pub sbwe: u8,
    pub cbwe: u8,
    pub bwpa: u8,
    pub siwp: u8,
    pub ciwp: u8,
    // DMA et conversion de caractères.
    pub dcnt: u8,
    pub cdma: u8,
    pub sda: u32,
    pub dda: u32,
    pub dtc: u16,
    pub brf: [u8; 16],
    /// Conversion de type 1 en cours : la console lit la BW-RAM, elle reçoit des caractères.
    pub cc1: bool,
    cc_line: u8,
    // Arithmétique (résultat sur 40 bits) et bits à longueur variable.
    pub mcnt: u8,
    pub ma: u16,
    pub mb: u16,
    pub mr: u64,
    pub of: bool,
    pub vbd: u8,
    pub vda: u32,
    vbit: u8,
    /// Octets de l'I-RAM et de la BW-RAM qui portent du code traduit ; code traduit vu par la fenêtre
    /// 0x6000-0x7FFF (un changement de bloc l'invalide).
    pub iram_code: Vec<u8>,
    pub bw_code: Vec<u8>,
    pub window_code: bool,
}

const MASK40: u64 = 0xFF_FFFF_FFFF;

impl Sa1 {
    pub fn new(battery: bool, bw_len: usize) -> Sa1 {
        // À la mise sous tension : processeur tenu en RESET, blocs 0 à 3, mémoires protégées.
        Sa1 { iram: vec![0; 0x800], battery, ccnt: 0x20, mmc: [0, 1, 2, 3], bwpa: 0xFF, iram_code: vec![0; 0x800], bw_code: vec![0; bw_len], ..Default::default() }
    }

    /// Position dans la cartouche d'une adresse (None hors de la mémoire morte). Banques 0xC0-0xFF : les
    /// quatre blocs de 1 Mio choisis par CXB, DXB, EXB et FXB ; 0x00-0x3F et 0x80-0xBF au-dessus de 0x8000 :
    /// les mêmes blocs par moitiés de banque si le bit 7 du registre est mis, sinon les blocs 0 à 3.
    #[inline]
    pub fn rom_offset(&self, bank: u8, a: u16) -> Option<usize> {
        if bank >= 0xC0 {
            Some((self.mmc[(bank as usize >> 4) & 3] as usize & 7) << 20 | (bank as usize & 15) << 16 | a as usize)
        } else if bank & 0x40 == 0 && a >= 0x8000 {
            let r = (bank as usize >> 5) & 1 | (bank as usize >> 6) & 2;
            let m = self.mmc[r] as usize;
            let block = if m & 0x80 != 0 { m & 7 } else { r };
            Some(block << 20 | (bank as usize & 0x1F) << 15 | (a as usize & 0x7FFF))
        } else {
            None
        }
    }

    /// Bits par point de la conversion de caractères (8, 4 ou 2).
    fn bpp(&self) -> usize {
        match self.cdma & 3 {
            0 => 8,
            1 => 4,
            _ => 2,
        }
    }

    /// Caractère `n` de l'image en points rangée dans la BW-RAM à partir de SDA (largeur de 2^n caractères,
    /// points de 2, 4 ou 8 bits, le premier dans les bits bas), converti en plans de bits de la console.
    pub fn cc_char(&self, bw: &[u8], n: usize) -> [u8; 64] {
        let bpp = self.bpp();
        let w = 1usize << ((self.cdma >> 2) & 7).min(5);
        let mut out = [0u8; 64];
        for y in 0..8 {
            let row = self.sda as usize + ((n / w) * 8 + y) * w * bpp + (n % w) * bpp;
            for x in 0..8 {
                let bit = x * bpp;
                let p = bw[(row + (bit >> 3)) % bw.len()] >> (bit & 7);
                for k in 0..bpp {
                    out[(k >> 1) * 16 + 2 * y + (k & 1)] |= ((p >> k) & 1) << (7 - x);
                }
            }
        }
        out
    }

    /// Opération lancée par l'écriture du haut de MB : multiplication signée, division (dividende signé,
    /// diviseur non signé, reste positif) ou somme cumulée des produits sur 40 bits.
    fn arith(&mut self) {
        let a = self.ma as i16 as i64;
        let prod = a * self.mb as i16 as i64;
        match self.mcnt & 3 {
            0 => self.mr = prod as u32 as u64,
            1 => {
                let b = self.mb as i64;
                self.mr = if b == 0 { 0 } else { (a.div_euclid(b) as u16 as u64) | (a.rem_euclid(b) as u64) << 16 };
                self.ma = 0;
            }
            _ => {
                let sum = ((self.mr << 24) as i64 >> 24) + prod;
                self.of = !(-(1i64 << 39)..1i64 << 39).contains(&sum);
                self.mr = sum as u64 & MASK40;
            }
        }
        self.mb = 0;
    }

    /// Seize bits de la cartouche à la position courante (le premier bit lu est le bit 0).
    fn vlb(&self, rom: &[u8]) -> u16 {
        let byte = |i: u32| {
            let a = self.vda.wrapping_add(i);
            self.rom_offset((a >> 16) as u8, a as u16).map_or(0, |o| rom[o % rom.len()]) as u32
        };
        ((byte(0) | byte(1) << 8 | byte(2) << 16) >> self.vbit) as u16
    }

    /// Avance de la longueur réglée (0 : seize bits).
    fn vlb_shift(&mut self) {
        let n = if self.vbd & 15 == 0 { 16 } else { self.vbd & 15 };
        let bit = self.vbit + n;
        self.vda = self.vda.wrapping_add(bit as u32 >> 3) & 0xFF_FFFF;
        self.vbit = bit & 7;
    }

    /// (longueur de ligne, période) de la minuterie : 341 points par ligne de l'image, ou compteur linéaire
    /// de 18 bits.
    fn timer_period(&self, lines: u32) -> (u32, u32) {
        if self.tmc & 0x80 != 0 {
            (512, 512 * 512)
        } else {
            (341, 341 * lines)
        }
    }

    /// La minuterie compte `dots` points ; IRQ si la position réglée est atteinte.
    fn timer_run(&mut self, dots: u64, lines: u32) {
        let (l, p) = self.timer_period(lines);
        let pos = self.tpos % p;
        let (h, v) = (self.hcnt as u32, self.vcnt as u32);
        // Distance jusqu'à la prochaine position qui déclenche (None : jamais).
        let dist = match self.tmc & 3 {
            0 => None,
            1 => (h < l).then(|| ((h + l - pos % l) % l, l)),
            2 => (v * l < p).then(|| ((v * l + p - pos) % p, p)),
            _ => (h < l && v * l < p).then(|| ((v * l + h + p - pos) % p, p)),
        };
        if let Some((d, period)) = dist {
            let d = if d == 0 { period } else { d };
            if dots >= d as u64 {
                self.cfr |= 0x40;
            }
        }
        self.tpos = ((pos as u64 + dots) % p as u64) as u32;
    }

    /// Bascule de la ligne NMI du second processeur (drapeau et autorisation) : front montant.
    fn nmi_edge(&mut self, before: bool) {
        if !before && self.cfr & self.cie & 0x10 != 0 {
            self.nmi_pending = true;
        }
    }

    /// Le second processeur a une IRQ à prendre (console, minuterie, fin de DMA).
    pub fn irq(&self) -> bool {
        self.cfr & self.cie & 0xE0 != 0
    }
}

impl Bus {
    fn chip(&self) -> &Sa1 {
        self.sa1.as_ref().unwrap()
    }
    fn chip_mut(&mut self) -> &mut Sa1 {
        self.sa1.as_mut().unwrap()
    }

    /// Bloc de 1 Mio de la cartouche où se trouve une adresse (dans la clé des blocs traduits : le code
    /// d'une même adresse change avec le Super MMC) ; 0 sans la puce.
    #[inline]
    pub fn rom_block(&self, addr: u32) -> u32 {
        match &self.sa1 {
            Some(s) => s.rom_offset((addr >> 16) as u8, addr as u16).map_or(0, |o| (o >> 20) as u32),
            None => 0,
        }
    }

    /// Ligne IRQ de la console tenue par la puce (IRQ du SA-1, conversion de caractères).
    fn sa1_irq_update(&mut self) {
        let s = self.chip();
        self.sa1_irq = s.sfr & s.sie & 0xA0 != 0;
        if self.sa1_irq {
            self.sync = true;
        }
    }

    fn code_written(&mut self) {
        self.code_dirty = true;
        self.sync = true;
        self.sa1_sync = true;
    }

    pub fn iram_set(&mut self, i: usize, v: u8) {
        let s = self.chip_mut();
        s.iram[i] = v;
        if s.iram_code[i] != 0 {
            self.code_written();
        }
    }

    fn bw_set(&mut self, i: usize, v: u8) {
        self.sram[i] = v;
        self.sram_dirty = true;
        if self.chip().bw_code[i] != 0 {
            self.code_written();
        }
    }

    /// Écriture dans l'I-RAM par la console ou par le SA-1 (`side`) : pages de 256 octets ouvertes une à
    /// une par SIWP et CIWP.
    pub fn iram_write(&mut self, i: usize, v: u8, side: bool) {
        let s = self.chip();
        if (if side { s.ciwp } else { s.siwp }) >> (i >> 8) & 1 != 0 {
            self.iram_set(i, v);
        }
    }

    /// Écriture dans la BW-RAM : le début (256 << BWPA octets) est protégé tant que le processeur qui écrit
    /// n'a pas son autorisation (SBWE, CBWE).
    pub fn bw_write(&mut self, i: usize, v: u8, side: bool) {
        let s = self.chip();
        if (if side { s.cbwe } else { s.sbwe }) & 0x80 != 0 || i >= 256usize << (s.bwpa & 15) {
            self.bw_set(i, v);
        }
    }

    /// Vue en points de la BW-RAM (banques 0x60-0x6F du SA-1) : un point de 2 ou 4 bits par adresse ;
    /// rend (octet, décalage, masque).
    fn bitmap_at(&self, v: usize) -> (usize, u32, u8) {
        if self.chip().bbf & 0x80 != 0 {
            ((v >> 2) % self.sram.len(), (v as u32 & 3) * 2, 3)
        } else {
            ((v >> 1) % self.sram.len(), (v as u32 & 1) * 4, 15)
        }
    }

    /// Lecture de la BW-RAM par la console pendant une conversion de type 1 : à chaque début de caractère
    /// le suivant est converti dans l'I-RAM (deux tampons alternés à partir de DDA), d'où vient l'octet.
    pub fn cc1_read(&mut self, o: usize) -> u8 {
        let len = self.sram.len();
        let s = self.chip();
        let size = s.bpp() * 8;
        let rel = (o + len - s.sda as usize % len) % len;
        let at = s.dda as usize + (rel / size & 1) * size;
        if rel % size == 0 {
            let c = s.cc_char(&self.sram, rel / size);
            for (k, &b) in c[..size].iter().enumerate() {
                self.iram_set((at + k) & 0x7FF, b);
            }
        }
        self.chip().iram[(at + rel % size) & 0x7FF]
    }

    /// Conversion de type 2 : les huit points d'une moitié du registre d'image deviennent une ligne de
    /// caractère dans l'I-RAM (seize lignes, deux caractères, à partir de DDA).
    fn cc2_row(&mut self, half: usize) {
        let s = self.chip();
        let (bpp, line) = (s.bpp(), s.cc_line as usize);
        let at = (s.dda as usize & !(bpp * 8 - 1)) + (line >> 3) * bpp * 8 + (line & 7) * 2;
        let px: [u8; 8] = s.brf[half * 8..half * 8 + 8].try_into().unwrap();
        for k in 0..bpp {
            let b = (0..8).fold(0, |b, x| b | ((px[x] >> k) & 1) << (7 - x));
            self.iram_set((at + (k >> 1) * 16 + (k & 1)) & 0x7FF, b);
        }
        self.chip_mut().cc_line = (line as u8 + 1) & 15;
    }

    /// DMA du SA-1 : DTC octets de la cartouche, de la BW-RAM ou de l'I-RAM vers l'I-RAM ou la BW-RAM.
    fn sa1_dma(&mut self) {
        let s = self.chip();
        let (dcnt, sda, dda, n) = (s.dcnt, s.sda, s.dda, s.dtc as u32);
        let len = self.sram.len();
        for i in 0..n {
            let (src, dst) = (sda.wrapping_add(i), dda.wrapping_add(i) as usize);
            let v = match dcnt & 3 {
                0 => self.chip().rom_offset((src >> 16) as u8, src as u16).map_or(0, |o| self.rom[o % self.rom.len()]),
                1 => self.sram[(src as usize & 0xF_FFFF) % len],
                _ => self.chip().iram[src as usize & 0x7FF],
            };
            if dcnt & 4 != 0 {
                self.bw_write((dst & 0xF_FFFF) % len, v, true);
            } else {
                self.iram_write(dst & 0x7FF, v, true);
            }
        }
        let s = self.chip_mut();
        s.clock += 2 * n as u64;
        s.cfr |= 0x20;
        self.sa1_sync = true;
    }

    /// La minuterie rattrape l'horloge de la console (un point : 4 cycles) : avant chaque bloc du SA-1 si
    /// elle peut interrompre, sinon quand elle est lue ou réglée.
    pub fn sa1_timer(&mut self) {
        let (now, lines) = (self.clock / 4, self.lines());
        let s = self.chip_mut();
        s.timer_run(now - s.timer_clock, lines);
        s.timer_clock = now;
    }

    pub fn sa1_reg_read(&mut self, a: u16) -> u8 {
        if a == 0x2302 {
            self.sa1_timer();
        }
        let lines = self.lines();
        let s = self.sa1.as_mut().unwrap();
        match a {
            0x2300 => (s.sfr & 0xA0) | (s.scnt & 0x5F),
            0x2301 => (s.cfr & 0xF0) | (s.ccnt & 0x0F),
            0x2302 => {
                s.latch = s.tpos;
                (s.latch % s.timer_period(lines).0) as u8
            }
            0x2303 => ((s.latch % s.timer_period(lines).0) >> 8) as u8,
            0x2304 => (s.latch / s.timer_period(lines).0) as u8,
            0x2305 => ((s.latch / s.timer_period(lines).0) >> 8) as u8,
            0x2306..=0x230A => (s.mr >> (8 * (a - 0x2306))) as u8,
            0x230B => (s.of as u8) << 7,
            0x230C => s.vlb(&self.rom) as u8,
            0x230D => {
                let v = (s.vlb(&self.rom) >> 8) as u8;
                if s.vbd & 0x80 != 0 {
                    s.vlb_shift();
                }
                v
            }
            0x230E => 0x01,
            _ => self.open_bus,
        }
    }

    pub fn sa1_reg_write(&mut self, a: u16, v: u8) {
        // Mot de 16 bits dont l'octet bas est à l'adresse `lo`.
        let set = |w: &mut u16, lo: u16| *w = if a == lo { (*w & 0xFF00) | v as u16 } else { (*w & 0x00FF) | (v as u16) << 8 };
        let set24 = |w: &mut u32, i: u16| *w = (*w & !(0xFF << (8 * i))) | (v as u32) << (8 * i);
        if (0x2210..=0x2215).contains(&a) {
            self.sa1_timer();
        }
        let s = self.sa1.as_mut().unwrap();
        let nmi = s.cfr & s.cie & 0x10 != 0;
        match a {
            0x2200 => {
                if s.ccnt & 0x20 != 0 && v & 0x20 == 0 {
                    s.reset_pending = true;
                }
                s.ccnt = v;
                s.cfr |= v & 0x90;
                s.nmi_edge(nmi);
                self.sync = true;
            }
            0x2201 => {
                s.sie = v;
                self.sa1_irq_update();
            }
            0x2202 => {
                s.sfr &= !(v & 0xA0);
                self.sa1_irq_update();
            }
            0x2203 | 0x2204 => set(&mut s.crv, 0x2203),
            0x2205 | 0x2206 => set(&mut s.cnv, 0x2205),
            0x2207 | 0x2208 => set(&mut s.civ, 0x2207),
            0x2209 => {
                s.scnt = v;
                s.sfr |= v & 0x80;
                self.sa1_sync = true;
                self.sa1_irq_update();
            }
            0x220A => {
                s.cie = v;
                s.nmi_edge(nmi);
                self.sa1_sync = true;
            }
            0x220B => {
                s.cfr &= !(v & 0xF0);
                self.sa1_sync = true;
            }
            0x220C | 0x220D => set(&mut s.snv, 0x220C),
            0x220E | 0x220F => set(&mut s.siv, 0x220E),
            0x2210 => s.tmc = v,
            0x2211 => s.tpos = 0,
            0x2212 | 0x2213 => {
                set(&mut s.hcnt, 0x2212);
                s.hcnt &= 0x1FF;
            }
            0x2214 | 0x2215 => {
                set(&mut s.vcnt, 0x2214);
                s.vcnt &= 0x1FF;
            }
            0x2220..=0x2223 => {
                s.mmc[a as usize & 3] = v;
                self.sync = true;
            }
            0x2224 | 0x2225 => {
                let r = if a == 0x2224 { &mut s.bmaps } else { &mut s.bmap };
                let changed = *r != v;
                *r = v;
                if changed && s.window_code {
                    self.code_written();
                }
            }
            0x2226 => s.sbwe = v,
            0x2227 => s.cbwe = v,
            0x2228 => s.bwpa = v,
            0x2229 => s.siwp = v,
            0x222A => s.ciwp = v,
            0x2230 => {
                s.dcnt = v;
                if v & 0x80 == 0 {
                    s.cc1 = false;
                }
            }
            0x2231 => {
                s.cdma = v;
                if v & 0x80 != 0 {
                    s.cc1 = false;
                    s.cc_line = 0;
                }
            }
            0x2232..=0x2234 => set24(&mut s.sda, a - 0x2232),
            0x2235 => set24(&mut s.dda, 0),
            0x2236 => {
                set24(&mut s.dda, 1);
                s.cc_line = 0;
                if s.dcnt & 0xB0 == 0xB0 {
                    // Type 1 : la console est prévenue, puis lit les caractères par son propre DMA.
                    s.cc1 = true;
                    s.sfr |= 0x20;
                    self.sa1_sync = true;
                    self.sa1_irq_update();
                } else if s.dcnt & 0xA4 == 0x80 {
                    self.sa1_dma();
                }
            }
            0x2237 => {
                set24(&mut s.dda, 2);
                if s.dcnt & 0xA4 == 0x84 {
                    self.sa1_dma();
                }
            }
            0x2238 | 0x2239 => set(&mut s.dtc, 0x2238),
            0x223F => s.bbf = v,
            0x2240..=0x224F => {
                s.brf[a as usize & 15] = v;
                if a & 7 == 7 && s.dcnt & 0xB0 == 0xA0 {
                    self.cc2_row((a as usize >> 3) & 1);
                }
            }
            0x2250 => {
                s.mcnt = v & 3;
                if v & 2 != 0 {
                    s.mr = 0;
                    s.of = false;
                }
            }
            0x2251 | 0x2252 => set(&mut s.ma, 0x2251),
            0x2253 => s.mb = (s.mb & 0xFF00) | v as u16,
            0x2254 => {
                s.mb = (s.mb & 0x00FF) | (v as u16) << 8;
                s.arith();
            }
            0x2258 => {
                s.vbd = v;
                // Mode fixe : chaque écriture avance ; mode automatique : la lecture du haut de la donnée.
                if v & 0x80 == 0 {
                    s.vlb_shift();
                }
            }
            0x2259..=0x225B => {
                set24(&mut s.vda, a - 0x2259);
                s.vbit = 0;
            }
            _ => {}
        }
    }

    /// Vecteur NMI ou IRQ de la console remplacé par SNV ou SIV (lecture de 00:FFEA-FFEF).
    pub fn sa1_vector(&self, a: u16) -> Option<u8> {
        let s = self.chip();
        let w = match a {
            0xFFEA | 0xFFEB if s.scnt & 0x10 != 0 => s.snv,
            0xFFEE | 0xFFEF if s.scnt & 0x40 != 0 => s.siv,
            _ => return None,
        };
        Some((w >> (8 * (a & 1))) as u8)
    }

    /// Position dans la BW-RAM d'une adresse de la console.
    #[inline]
    pub fn bw_offset(&self, bank: u8, a: u16) -> Option<usize> {
        if (0x40..0x50).contains(&bank) {
            Some(((bank as usize & 15) << 16 | a as usize) % self.sram.len())
        } else if bank & 0x40 == 0 && (0x6000..0x8000).contains(&a) {
            Some(((self.chip().bmaps as usize & 0x1F) << 13 | (a as usize & 0x1FFF)) % self.sram.len())
        } else {
            None
        }
    }

    /// Fenêtre 0x6000-0x7FFF du SA-1 : bloc de la BW-RAM, ou de sa vue en points (bit 7 de BMAP).
    fn sa1_window(&self, a: u16) -> Result<usize, usize> {
        let m = self.chip().bmap as usize;
        if m & 0x80 != 0 {
            Err((m & 0x7F) << 13 | (a as usize & 0x1FFF))
        } else {
            Ok(((m & 0x1F) << 13 | (a as usize & 0x1FFF)) % self.sram.len())
        }
    }

    /// Lecture par le SA-1 : I-RAM en 0x0000-0x07FF et 0x3000-0x37FF, registres, BW-RAM (fenêtre, banques
    /// 0x40-0x4F, vue en points 0x60-0x6F), cartouche. Ni la mémoire de travail ni les registres de la console.
    pub fn sa1_peek(&mut self, addr: u32) -> u8 {
        let (bank, a) = ((addr >> 16) as u8, addr as u16);
        let bitmap = |b: &Bus, v: usize| {
            let (i, shift, mask) = b.bitmap_at(v);
            (b.sram[i] >> shift) & mask
        };
        if bank & 0x40 == 0 {
            match a {
                0x0000..=0x07FF | 0x3000..=0x37FF => return self.chip().iram[a as usize & 0x7FF],
                0x2200..=0x23FF => return self.sa1_reg_read(a),
                0x6000..=0x7FFF => {
                    return match self.sa1_window(a) {
                        Ok(i) => self.sram[i],
                        Err(v) => bitmap(self, v),
                    }
                }
                0xFFE0..=0xFFFF if bank == 0 => {
                    if let Some(v) = self.chip().vector {
                        return (v >> (8 * (a & 1))) as u8;
                    }
                }
                _ => {}
            }
        } else if (0x40..0x50).contains(&bank) {
            return self.sram[(addr as usize & 0xF_FFFF) % self.sram.len()];
        } else if (0x60..0x70).contains(&bank) {
            return bitmap(self, addr as usize & 0xF_FFFF);
        }
        self.chip().rom_offset(bank, a).map_or(0, |o| self.rom[if o < self.rom.len() { o } else { o % self.rom.len() }])
    }

    pub fn sa1_poke(&mut self, addr: u32, v: u8) {
        let (bank, a) = ((addr >> 16) as u8, addr as u16);
        let view = if bank & 0x40 == 0 {
            match a {
                0x0000..=0x07FF | 0x3000..=0x37FF => return self.iram_write(a as usize & 0x7FF, v, true),
                0x2200..=0x23FF => return self.sa1_reg_write(a, v),
                0x6000..=0x7FFF => self.sa1_window(a),
                _ => return,
            }
        } else if (0x40..0x50).contains(&bank) {
            Ok((addr as usize & 0xF_FFFF) % self.sram.len())
        } else if (0x60..0x70).contains(&bank) {
            Err(addr as usize & 0xF_FFFF)
        } else {
            return;
        };
        match view {
            Ok(i) => self.bw_write(i, v, true),
            Err(p) => {
                let (i, shift, mask) = self.bitmap_at(p);
                self.bw_write(i, (self.sram[i] & !(mask << shift)) | (v & mask) << shift, true);
            }
        }
    }

    /// Octet de code pour le recompilateur du SA-1, sans aucun effet.
    pub fn sa1_code_byte(&self, addr: u32) -> u8 {
        let (bank, a) = ((addr >> 16) as u8, addr as u16);
        if bank & 0x40 == 0 && (a < 0x800 || (0x3000..0x3800).contains(&a)) {
            self.chip().iram[a as usize & 0x7FF]
        } else if bank & 0x40 == 0 && (0x6000..0x8000).contains(&a) {
            self.sa1_window(a).map_or(0xFF, |i| self.sram[i])
        } else if (0x40..0x50).contains(&bank) {
            self.sram[(addr as usize & 0xF_FFFF) % self.sram.len()]
        } else {
            self.chip().rom_offset(bank, a).map_or(0xFF, |o| self.rom[o % self.rom.len()])
        }
    }

    /// Note qu'un octet de mémoire vive porte du code traduit (pour la console, ou pour le SA-1 : `side`) ;
    /// faux si l'adresse est dans la cartouche.
    pub fn mark_code(&mut self, addr: u32, side: bool) -> bool {
        if !side {
            if let Some(i) = Bus::wram_index(addr) {
                self.code_map[i] = 1;
                return true;
            }
        }
        let (bank, a) = ((addr >> 16) as u8, addr as u16);
        if self.sa1.is_none() {
            // Code dans la mémoire de la cartouche : toute écriture dans celle-ci le fera oublier.
            let in_sram = self.sram_offset(bank, a).is_some();
            self.sram_code |= in_sram;
            return in_sram;
        }
        let low = bank & 0x40 == 0;
        let bw = if low && (0x6000..0x8000).contains(&a) {
            self.chip_mut().window_code = true;
            if side { self.sa1_window(a).ok() } else { self.bw_offset(bank, a) }
        } else if (0x40..0x50).contains(&bank) {
            self.bw_offset(bank, a)
        } else if low && ((0x3000..0x3800).contains(&a) || side && a < 0x800) {
            self.chip_mut().iram_code[a as usize & 0x7FF] = 1;
            return true;
        } else {
            return false;
        };
        if let Some(i) = bw {
            self.chip_mut().bw_code[i] = 1;
        }
        true
    }
}

/// Le bus vu du SA-1 : chaque cycle dure 2 cycles de l'horloge maîtresse (4 pour la BW-RAM).
pub struct Sa1Bus<'a>(pub &'a mut Bus);

impl Sa1Bus<'_> {
    /// Temps de `n` lectures de code dans la cartouche.
    #[inline]
    pub fn rom_time(&mut self, n: u32) {
        self.0.sa1.as_mut().unwrap().clock += 2 * n as u64;
    }
    /// Temps d'une lecture de code, sans la lecture.
    #[inline]
    pub fn fetch_time(&mut self, addr: u32) {
        self.tick(addr);
    }
    #[inline]
    fn tick(&mut self, addr: u32) {
        let slow = if addr & 0x40_0000 != 0 { addr < 0x70_0000 } else { addr & 0xE000 == 0x6000 };
        self.0.sa1.as_mut().unwrap().clock += if slow { 4 } else { 2 };
    }
}

impl Bus65 for Sa1Bus<'_> {
    #[inline]
    fn read(&mut self, addr: u32) -> u8 {
        self.tick(addr);
        self.0.sa1_peek(addr)
    }
    #[inline]
    fn write(&mut self, addr: u32, v: u8) {
        self.tick(addr);
        self.0.sa1_poke(addr, v);
    }
    #[inline]
    fn idle(&mut self) {
        self.0.sa1.as_mut().unwrap().clock += 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snes::Snes;
    use crate::system::Machine;

    /// Cartouche d'essai de 8 Mio : chaque octet vaut le numéro de sa page de 32 Kio ; en-tête SA-1 avec
    /// 32 Kio de BW-RAM.
    fn rom() -> Vec<u8> {
        let mut r: Vec<u8> = (0..8usize << 20).map(|i| (i >> 15) as u8).collect();
        r[0x7FC0..0x7FD5].copy_from_slice(b"ESSAI SA-1           ");
        r[0x7FD5..0x7FD9].copy_from_slice(&[0x23, 0x35, 0x0D, 0x05]);
        r[0x7FFC..0x7FFE].copy_from_slice(&[0x00, 0x80]);
        r
    }
    fn bus() -> Bus {
        let mut b = Bus::new(rom()).unwrap();
        assert!(b.sa1.is_some() && b.sram.len() == 0x8000);
        // Écritures ouvertes aux deux processeurs.
        for (a, v) in [(0x2226, 0x80), (0x2227, 0x80), (0x2229, 0xFF), (0x222A, 0xFF)] {
            b.poke(a, v);
        }
        b
    }
    fn word(b: &mut Bus, a: u32, n: u32) -> u64 {
        (0..n).fold(0, |w, i| w | (b.sa1_peek(a + i) as u64) << (8 * i))
    }
    /// Point (x, y) d'un caractère en plans de bits.
    fn pixel(c: &[u8], bpp: usize, x: usize, y: usize) -> u8 {
        (0..bpp).fold(0, |p, k| p | ((c[(k >> 1) * 16 + 2 * y + (k & 1)] >> (7 - x)) & 1) << k)
    }

    #[test]
    fn super_mmc() {
        let mut b = bus();
        // Au départ : blocs 0 à 3, vus par moitiés de banque (0x00, 0x20, 0x80, 0xA0) et en entier (0xC0-0xFF).
        for (a, page) in [(0x00_8000, 0), (0x1F_FFFF, 31), (0x20_8000, 32), (0x80_8000, 64), (0xA0_8000, 96), (0xBF_8000, 127), (0xC0_0000, 0), (0xC1_8000, 3), (0xD0_0000, 32), (0xE0_0000, 64), (0xFF_8000, 127)] {
            assert_eq!(b.peek(a), page, "{a:06X}");
            assert_eq!(b.sa1_peek(a), page, "{a:06X} (SA-1)");
        }
        // CXB sans le bit 7 : seules les banques 0xC0-0xCF changent.
        b.poke(0x2220, 0x04);
        assert_eq!((b.peek(0xC0_0000), b.peek(0xCF_8000), b.peek(0x00_8000)), (128, 159, 0));
        // Avec le bit 7 : les banques 0x00-0x1F suivent.
        b.poke(0x2220, 0x84);
        assert_eq!((b.peek(0x00_8000), b.peek(0x1F_8000), b.sa1_peek(0x01_8000)), (128, 159, 129));
        b.poke(0x2223, 0x86);
        assert_eq!((b.peek(0xA0_8000), b.peek(0xF0_0000), b.peek(0x80_8000)), (192, 192, 64));
        // Le bloc entre dans la clé des blocs traduits.
        assert_eq!((b.rom_block(0x00_8000), b.rom_block(0xA0_8000), b.rom_block(0x80_8000), b.rom_block(0x00_3000)), (4, 6, 2, 0));
    }

    #[test]
    fn arithmetic() {
        let mut b = bus();
        let op = |b: &mut Bus, mode: Option<u8>, ma: i32, mb: i32| {
            if let Some(m) = mode {
                b.sa1_poke(0x2250, m);
            }
            for (a, v) in [(0x2251, ma), (0x2252, ma >> 8), (0x2253, mb), (0x2254, mb >> 8)] {
                b.sa1_poke(a, v as u8);
            }
            (word(b, 0x2306, 5), b.sa1_peek(0x230B))
        };
        assert_eq!(op(&mut b, Some(0), -3, 5), ((-15i32) as u32 as u64, 0));
        assert_eq!(op(&mut b, None, -300, -200), (60000, 0));
        // Le multiplicande reste, le multiplicateur est vidé.
        assert_eq!((b.chip().ma, b.chip().mb), (-300i16 as u16, 0));
        // Division : quotient signé, reste positif ; diviseur non signé ; par zéro : résultat nul.
        assert_eq!(op(&mut b, Some(1), -7, 2), (0x0001_FFFC, 0));
        assert_eq!(op(&mut b, None, 1000, 0xFFFF), (1000 << 16, 0));
        assert_eq!(op(&mut b, None, 20000, 7), (1 << 16 | 2857, 0));
        assert_eq!(op(&mut b, None, 5, 0), (0, 0));
        // Somme cumulée sur 40 bits, remise à zéro par l'écriture de la commande.
        assert_eq!(op(&mut b, Some(2), -1, 1), (MASK40, 0));
        assert_eq!(op(&mut b, None, 100, 100), (9999, 0));
        b.sa1_poke(0x2250, 2);
        let mut last = (0, 0);
        for _ in 0..512 {
            last = op(&mut b, None, 0x7FFF, 0x7FFF);
            assert_eq!(last.1, 0);
        }
        assert_eq!(last.0, 512 * 0x3FFF_0001);
        // Dépassement des 40 bits signés.
        assert_eq!(op(&mut b, None, 0x7FFF, 0x7FFF), ((513 * 0x3FFF_0001u64) & MASK40, 0x80));
    }

    #[test]
    fn variable_length_bits() {
        let mut r = rom();
        let data = [0xB5u8, 0x3C, 0xA7, 0x12, 0xF0, 0x0D, 0x99, 0x5E, 0x01, 0xC3];
        r[0x8000..0x800A].copy_from_slice(&data);
        let bits = data.iter().rev().fold(0u128, |w, &x| w << 8 | x as u128);
        let mut b = Bus::new(r).unwrap();
        let start = |b: &mut Bus, mode: u8| {
            b.sa1_poke(0x2258, mode);
            for (i, v) in [0x00, 0x80, 0x01].into_iter().enumerate() {
                b.sa1_poke(0x2259 + i as u32, v);
            }
        };
        // Mode fixe : la donnée reste jusqu'à l'écriture suivante de la longueur.
        start(&mut b, 0x03);
        let mut at = 0;
        for n in [3u32, 3, 7, 16, 1, 15, 4] {
            assert_eq!(word(&mut b, 0x230C, 2), (bits >> at) as u16 as u64, "bit {at}");
            assert_eq!(word(&mut b, 0x230C, 2), (bits >> at) as u16 as u64);
            b.sa1_poke(0x2258, n as u8 & 15);
            at += n;
        }
        // Mode automatique : la lecture de l'octet haut avance.
        start(&mut b, 0x85);
        for i in 0..10 {
            assert_eq!(word(&mut b, 0x230C, 2), (bits >> (5 * i)) as u16 as u64, "champ {i}");
        }
    }

    #[test]
    fn bitmap_and_protections() {
        let mut b = bus();
        // Vue en points : 4 bits par adresse (premier point dans les bits bas), puis 2 bits.
        for (i, p) in [0x1, 0x2, 0xF, 0x3].into_iter().enumerate() {
            b.sa1_poke(0x60_0000 + i as u32, p);
        }
        assert_eq!(b.sram[..2], [0x21, 0x3F]);
        assert_eq!((b.sa1_peek(0x60_0002), b.sa1_peek(0x40_0001), b.peek(0x40_0000)), (0xF, 0x3F, 0x21));
        b.sa1_poke(0x223F, 0x80);
        for (i, p) in [1, 2, 3, 0, 3].into_iter().enumerate() {
            b.sa1_poke(0x60_0100 + i as u32, p);
        }
        assert_eq!(b.sram[0x40..0x42], [0x39, 0x03]);
        assert_eq!(b.sa1_peek(0x60_0102), 3);
        // Fenêtre du SA-1 sur la vue en points (bit 7 de BMAP), puis sur un bloc de la BW-RAM.
        b.sa1_poke(0x2225, 0x81);
        b.sa1_poke(0x00_6005, 2);
        assert_eq!((b.sram[0x801], b.sa1_peek(0x00_6005), b.sa1_peek(0x00_6004)), (0x08, 2, 0));
        b.sa1_poke(0x2225, 0x02);
        b.sa1_poke(0x80_7FFF, 0xAB);
        assert_eq!(b.sram[0x5FFF], 0xAB);
        // Fenêtre de la console (BMAPS).
        b.poke(0x2224, 0x03);
        b.poke(0x00_6000, 0xCD);
        assert_eq!((b.sram[0x6000], b.peek(0xBF_6000), b.peek(0x43_6000)), (0xCD, 0xCD, 0xCD));
        // Début de la BW-RAM protégé (256 << 1 octets) pour le processeur sans autorisation.
        b.poke(0x2228, 0x01);
        b.poke(0x2226, 0x00);
        b.poke(0x40_01FF, 0x11);
        b.poke(0x40_0200, 0x22);
        b.sa1_poke(0x40_01FE, 0x33);
        assert_eq!(b.sram[0x1FE..0x201], [0x33, 0x00, 0x22]);
        b.poke(0x2227, 0x00);
        b.sa1_poke(0x40_01FE, 0x44);
        b.sa1_poke(0x60_0000, 0);
        assert_eq!((b.sram[0x1FE], b.sram[0]), (0x33, 0x21));
        // I-RAM : pages de 256 octets ouvertes par SIWP (console) et CIWP (SA-1).
        b.poke(0x2229, 0x02);
        b.sa1_poke(0x222A, 0x04);
        for a in [0x3000, 0x3100, 0x3200] {
            b.poke(a, 0x55);
            b.sa1_poke(a + 1, 0x66);
        }
        let i = &b.chip().iram;
        assert_eq!((i[0], i[1], i[0x100], i[0x101], i[0x200], i[0x201]), (0, 0, 0x55, 0, 0, 0x66));
        assert_eq!((b.peek(0x3100), b.sa1_peek(0x0201), b.sa1_peek(0x80_3201)), (0x55, 0x66, 0x66));
    }

    #[test]
    fn character_conversion_1() {
        for (depth, bpp, wide) in [(0u8, 8usize, 4usize), (1, 4, 2), (2, 2, 8)] {
            let mut b = bus();
            // Image de `wide` caractères de large à l'adresse 0x40:0400.
            let point = |x: usize, y: usize| ((x * 7 + y * 13 + x * y) & ((1 << bpp) - 1)) as u8;
            for y in 0..16 {
                for x in 0..wide * 8 {
                    let bit = (y * wide * 8 + x) * bpp;
                    b.sram[0x400 + (bit >> 3)] |= point(x, y) << (bit & 7);
                }
            }
            b.sa1_poke(0x2230, 0xB0);
            b.sa1_poke(0x2231, (wide.trailing_zeros() as u8) << 2 | depth);
            for (a, v) in [(0x2232, 0x00), (0x2233, 0x04), (0x2234, 0x40), (0x2235, 0x00), (0x2236, 0x33)] {
                b.sa1_poke(a, v);
            }
            // La console est prévenue (IRQ si elle l'autorise), puis lit les caractères là où est l'image.
            assert_eq!(b.peek(0x2300) & 0x20, 0x20);
            assert!(!b.sa1_irq);
            b.poke(0x2201, 0x20);
            assert!(b.sa1_irq);
            b.poke(0x2202, 0x20);
            assert!(!b.sa1_irq);
            let size = bpp * 8;
            for n in 0..2 * wide {
                let c: Vec<u8> = (0..size).map(|i| b.peek(0x40_0400 + (n * size + i) as u32)).collect();
                for y in 0..8 {
                    for x in 0..8 {
                        assert_eq!(pixel(&c, bpp, x, y), point((n % wide) * 8 + x, (n / wide) * 8 + y), "{bpp} bits, caractère {n}, point {x},{y}");
                    }
                }
                // Le caractère est passé par l'I-RAM (deux tampons alternés à partir de DDA).
                let at = 0x300 + (n & 1) * size;
                assert_eq!(b.chip().iram[at..at + size], c[..]);
            }
            // Fin de la conversion : la BW-RAM est relue telle quelle.
            b.poke(0x2231, 0x80);
            assert_eq!(b.peek(0x40_0400), b.sram[0x400]);
        }
    }

    #[test]
    fn character_conversion_2() {
        for (depth, bpp) in [(0u8, 8usize), (1, 4), (2, 2)] {
            let mut b = bus();
            let point = |x: usize, y: usize| ((x * 5 + y * 3 + x * y) & ((1 << bpp) - 1)) as u8;
            b.sa1_poke(0x2230, 0xA0);
            b.sa1_poke(0x2231, depth);
            b.sa1_poke(0x2235, 0x80);
            b.sa1_poke(0x2236, 0x31);
            // Seize lignes de huit points, par les deux moitiés du registre d'image tour à tour.
            for y in 0..16 {
                for x in 0..8 {
                    b.sa1_poke(0x2240 + ((y & 1) * 8 + x) as u32, point(x, y));
                }
            }
            for n in 0..2 {
                let c = &b.chip().iram[0x180 + n * bpp * 8..][..bpp * 8];
                for y in 0..8 {
                    for x in 0..8 {
                        assert_eq!(pixel(c, bpp, x, y), point(x, n * 8 + y), "{bpp} bits, caractère {n}, point {x},{y}");
                    }
                }
            }
        }
    }

    #[test]
    fn dma_timer_messages() {
        let mut b = bus();
        // DMA de la cartouche vers l'I-RAM (lancé par l'écriture du milieu de DDA).
        for (a, v) in [(0x2230, 0x80), (0x2232, 0xFE), (0x2233, 0xFF), (0x2234, 0xC1), (0x2238, 0x04), (0x2239, 0x00), (0x2235, 0x10), (0x2236, 0x30)] {
            b.sa1_poke(a, v);
        }
        assert_eq!(b.chip().iram[0x10..0x14], [3, 3, 4, 4]);
        assert_eq!(b.sa1_peek(0x2301) & 0x20, 0x20);
        assert!(!b.chip().irq());
        b.sa1_poke(0x220A, 0x20);
        assert!(b.chip().irq());
        b.sa1_poke(0x220B, 0x20);
        assert!(!b.chip().irq());
        // De l'I-RAM vers la BW-RAM (lancé par l'écriture du haut de DDA).
        for (a, v) in [(0x2230, 0x86), (0x2232, 0x10), (0x2233, 0x30), (0x2234, 0x00), (0x2235, 0x00), (0x2236, 0x20), (0x2237, 0x40)] {
            b.sa1_poke(a, v);
        }
        assert_eq!(b.sram[0x2000..0x2004], [3, 3, 4, 4]);
        // Minuterie de l'image : IRQ au point H = 100 de la ligne V = 2 (341 points de 4 cycles par ligne).
        b.sa1_poke(0x220B, 0xF0);
        for (a, v) in [(0x2212, 100), (0x2213, 0), (0x2214, 2), (0x2215, 0), (0x2210, 0x03), (0x2211, 0)] {
            b.sa1_poke(a, v);
        }
        b.clock = 4 * (2 * 341 + 99);
        b.sa1_timer();
        assert_eq!(b.sa1_peek(0x2301) & 0x40, 0);
        assert_eq!((word(&mut b, 0x2302, 2), word(&mut b, 0x2304, 2)), (99, 2));
        b.clock += 4;
        b.sa1_timer();
        assert_eq!(b.sa1_peek(0x2301) & 0x40, 0x40);
        // Minuterie linéaire de 18 bits : H seul, tous les 512 points.
        b.sa1_poke(0x220B, 0x40);
        b.sa1_poke(0x2210, 0x81);
        b.sa1_poke(0x2211, 0);
        b.clock += 4 * 99;
        b.sa1_timer();
        assert_eq!(b.sa1_peek(0x2301) & 0x40, 0);
        b.clock += 4 * 514;
        b.sa1_timer();
        assert_eq!(b.sa1_peek(0x2301) & 0x40, 0x40);
        assert_eq!((word(&mut b, 0x2302, 2), word(&mut b, 0x2304, 2)), (101, 1));
        // Messages et interruptions entre les deux processeurs ; vecteurs de la console remplacés.
        b.sa1_poke(0x220B, 0xF0);
        b.poke(0x2200, 0x95);
        assert_eq!(b.sa1_peek(0x2301), 0x95);
        assert!(!b.chip().nmi_pending && !b.chip().irq());
        b.sa1_poke(0x220A, 0x90);
        assert!(b.chip().nmi_pending && b.chip().irq());
        for (a, v) in [(0x220C, 0x34), (0x220D, 0x12), (0x220E, 0x78), (0x220F, 0x56)] {
            b.poke(a, v);
        }
        assert_eq!((b.peek(0xFFEA), b.peek(0xFFEE)), (0, 0));
        b.sa1_poke(0x2209, 0xD3);
        assert_eq!(b.peek(0x2300), 0xD3);
        assert_eq!((b.peek(0xFFEA), b.peek(0xFFEB), b.peek(0xFFEE), b.peek(0xFFEF), b.peek(0xFFEC)), (0x34, 0x12, 0x78, 0x56, 0));
        b.poke(0x2201, 0x80);
        assert!(b.sa1_irq);
        b.poke(0x2202, 0x80);
        assert!(!b.sa1_irq && b.peek(0x2300) == 0x53);
    }

    /// Les deux processeurs recompilés : la console lance le SA-1, qui écrit dans l'I-RAM et la BW-RAM
    /// (par du code copié dans l'I-RAM), reçoit une IRQ de la console et lui en renvoie une.
    #[test]
    fn second_processor() {
        let mut r = rom();
        // Console (00:8000) : CRV = 0x9000, CIV = 0x9100, SIV = 0x8100, sortie de RESET, attente du message 1
        // puis IRQ vers le SA-1 ; sa routine d'IRQ (00:8100) note le message reçu en mémoire de travail.
        let main = [
            0x78, 0xA9, 0xFF, 0x8D, 0x29, 0x22, 0xA9, 0x90, 0x8D, 0x04, 0x22, 0x9C, 0x03, 0x22, 0xA9, 0x91, 0x8D, 0x08, 0x22, 0x9C, 0x07, 0x22, //
            0xA9, 0x81, 0x8D, 0x0F, 0x22, 0x9C, 0x0E, 0x22, 0xA9, 0x80, 0x8D, 0x01, 0x22, 0x9C, 0x00, 0x22, //
            0xAD, 0x00, 0x23, 0x29, 0x0F, 0xC9, 0x01, 0xD0, 0xF7, 0xA9, 0x80, 0x8D, 0x00, 0x22, 0x58, 0x80, 0xFE,
        ];
        let main_irq = [0xAD, 0x00, 0x23, 0x8D, 0x00, 0x01, 0xA9, 0x80, 0x8D, 0x02, 0x22, 0x40];
        // SA-1 (00:9000) : protections ouvertes, routine copiée de la cartouche (00:9080) dans l'I-RAM et
        // appelée là, message 1, attente (WAI) de l'IRQ ; sa routine (00:9100) : message 2 et IRQ à la console.
        let sa1 = [
            0xA9, 0xFF, 0x8D, 0x2A, 0x22, 0xA9, 0x80, 0x8D, 0x27, 0x22, 0x8D, 0x0A, 0x22, 0xA2, 0x07, 0xBD, 0x80, 0x90, 0x9D, 0x00, 0x32, 0xCA, 0x10, 0xF7, //
            0x20, 0x00, 0x32, 0xA9, 0x41, 0x8D, 0x09, 0x22, 0x58, 0xCB, 0xA9, 0x77, 0x8D, 0x01, 0x30, 0xDB,
        ];
        let sa1_ram = [0xA9, 0x5A, 0x8F, 0x34, 0x12, 0x40, 0x60, 0xEA];
        let sa1_irq = [0xA9, 0x80, 0x8D, 0x0B, 0x22, 0xA9, 0xC2, 0x8D, 0x09, 0x22, 0x40];
        for (at, code) in [(0x0000, &main[..]), (0x0100, &main_irq[..]), (0x1000, &sa1[..]), (0x1080, &sa1_ram[..]), (0x1100, &sa1_irq[..])] {
            r[at..at + code.len()].copy_from_slice(code);
        }
        r[0x7FFE..0x8000].copy_from_slice(&[0x00, 0x81]);
        for verify in [false, true] {
            let mut m = Snes::new(r.clone(), None).unwrap();
            m.verify = verify;
            m.run_frame(0);
            let s = m.bus.sa1.as_ref().unwrap();
            assert_eq!((s.iram[0x200], s.iram[1], m.bus.sram[0x1234]), (0xA9, 0x77, 0x5A));
            assert_eq!((m.sa1_cpu.stp, m.bus.wram[0x100], s.sfr, s.cfr & 0x80), (1, 0xC2, 0, 0));
            assert!(m.sa1_blocks_run > 5 && m.mismatches == 0, "{:?}", m.verify_log);
        }
        // Sauvegarde de la BW-RAM : écrite dans le dossier du jeu, relue au lancement suivant ; pas de
        // sauvegarde pour une cartouche sans pile (type 34).
        let dir = std::env::temp_dir().join(format!("rcn-essai-sa1-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut m = Snes::new(r.clone(), Some(&dir)).unwrap();
        m.run_frame(0);
        m.flush();
        let m = Snes::new(r.clone(), Some(&dir)).unwrap();
        assert_eq!((m.bus.sram[0x1234], m.save_ram().map(|d| d.len())), (0x5A, Some(0x8000)));
        let _ = std::fs::remove_dir_all(&dir);
        r[0x7FD6] = 0x34;
        let mut m = Snes::new(r, None).unwrap();
        m.run_frame(0);
        assert!(m.bus.sram[0x1234] == 0x5A && m.save_ram().is_none());
    }
}
