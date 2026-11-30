//! Mémoires de la DS : une seule arène (mémoire principale, WRAM, TCM, BIOS, VRAM), tables de pages de
//! 16 Ko de chaque processeur, répartition des banques de VRAM.
use crate::arm::{PAGE_BITS, SLOW};

pub const MAIN: u32 = 0;
pub const MAIN_SIZE: u32 = 0x40_0000;
pub const SWRAM: u32 = 0x40_0000;
pub const WRAM7: u32 = 0x40_8000;
pub const ITCM: u32 = 0x41_8000;
pub const DTCM: u32 = 0x42_0000;
pub const BIOS9: u32 = 0x42_4000;
pub const BIOS7: u32 = 0x42_8000;
/// Page nulle (VRAM non branchée, lue par les moteurs graphiques).
pub const ZERO: u32 = 0x42_C000;
pub const VRAM: u32 = 0x43_0000;
pub const ARENA: usize = 0x4D_4000;
pub const PAGE: u32 = 1 << PAGE_BITS;

/// Banques A à I : position dans l'arène et taille.
pub const BANKS: [(u32, u32); 9] = [
    (VRAM, 0x20000),
    (VRAM + 0x20000, 0x20000),
    (VRAM + 0x40000, 0x20000),
    (VRAM + 0x60000, 0x20000),
    (VRAM + 0x80000, 0x10000),
    (VRAM + 0x90000, 0x4000),
    (VRAM + 0x94000, 0x4000),
    (VRAM + 0x98000, 0x8000),
    (VRAM + 0xA0000, 0x4000),
];
/// Adresses des banques en mode LCDC.
const LCDC: [u32; 9] = [0x00000, 0x20000, 0x40000, 0x60000, 0x80000, 0x90000, 0x94000, 0x98000, 0xA0000];

/// Pages d'une zone de VRAM : banques branchées (masque) et position de la première dans l'arène.
#[derive(Clone)]
pub struct Zone {
    pub masks: Vec<u16>,
    pub at: Vec<u32>,
}
impl Zone {
    fn new(pages: usize) -> Zone {
        Zone { masks: vec![0; pages], at: vec![ZERO; pages] }
    }
    fn clear(&mut self) {
        self.masks.fill(0);
    }
    fn add(&mut self, page: u32, bank: usize) {
        let n = self.masks.len() as u32;
        self.masks[(page % n) as usize] |= 1 << bank;
    }
    fn finish(&mut self) {
        for (p, &m) in self.masks.iter().enumerate() {
            self.at[p] = if m == 0 { ZERO } else { place(m.trailing_zeros() as usize, p as u32) };
        }
    }
    #[inline]
    pub fn off(&self, a: u32) -> usize {
        // SAFETY : le nombre de pages est une puissance de deux, l.indice est masqué.
        unsafe { (*self.at.get_unchecked((a >> PAGE_BITS) as usize & (self.at.len() - 1)) + (a & (PAGE - 1))) as usize }
    }
}
/// Position, dans l'arène, de la page `page` d'une zone prise dans la banque.
fn place(bank: usize, page: u32) -> u32 {
    BANKS[bank].0 + ((page << PAGE_BITS) & (BANKS[bank].1 - 1))
}

pub struct Mem {
    arena: Vec<u64>,
    pub base: *mut u8,
    pub code_map: Vec<u8>,
    /// Tables par processeur (0 : ARM9, 1 : ARM7) : lecture, écriture, écriture 8 bits, code.
    pub maps: [[Vec<u32>; 4]; 2],
    pub vramcnt: [u8; 9],
    pub wramcnt: u8,
    pub abg: Zone,
    pub aobj: Zone,
    pub bbg: Zone,
    pub bobj: Zone,
    pub lcdc: Zone,
    pub arm7: Zone,
    /// Textures (4 × 128 Ko) et palettes de textures (6 × 16 Ko, deux pages nulles ensuite).
    pub tex: Zone,
    pub texpal: Zone,
    /// Palettes étendues : fonds A et B (32 Ko : 2 pages de 16 Ko), OBJ A et B (8 Ko).
    pub abgext: Zone,
    pub bbgext: Zone,
    pub aobjext: Zone,
    pub bobjext: Zone,
    /// TCM de l'ARM9.
    pub itcm_size: u32,
    pub dtcm_base: u32,
    pub dtcm_size: u32,
    pub cp15_ctl: u32,
    pub itcm_reg: u32,
    pub dtcm_reg: u32,
    /// Tables changées : les caches de blocs sont à revoir, le bloc en cours s'arrête.
    pub remapped: bool,
}

// SAFETY : `base` désigne l'arène possédée par cette structure.
unsafe impl Send for Mem {}

impl Mem {
    pub fn new() -> Mem {
        let mut arena = vec![0u64; ARENA / 8];
        let base = arena.as_mut_ptr() as *mut u8;
        let table = || vec![SLOW; 1 << 18];
        let set = || [table(), table(), table(), table()];
        let mut m = Mem {
            arena,
            base,
            code_map: vec![0; ARENA / 16 + 16],
            maps: [set(), set()],
            vramcnt: [0; 9],
            wramcnt: 3,
            abg: Zone::new(32),
            aobj: Zone::new(16),
            bbg: Zone::new(8),
            bobj: Zone::new(8),
            lcdc: Zone::new(64),
            arm7: Zone::new(16),
            tex: Zone::new(32),
            texpal: Zone::new(8),
            abgext: Zone::new(2),
            bbgext: Zone::new(2),
            aobjext: Zone::new(1),
            bobjext: Zone::new(1),
            itcm_size: 0,
            dtcm_base: 0,
            dtcm_size: 0,
            cp15_ctl: 0x78,
            itcm_reg: 0,
            dtcm_reg: 0,
            remapped: false,
        };
        m.update_vram();
        m.rebuild(0, 0, 1 << 18);
        m.rebuild(1, 0, 1 << 18);
        m
    }

    #[inline]
    pub fn bytes(&self) -> &[u8] {
        // SAFETY : arène de ARENA octets, possédée par cette structure.
        unsafe { std::slice::from_raw_parts(self.base, ARENA) }
    }
    #[inline]
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let _ = &mut self.arena;
        // SAFETY : voir `bytes`.
        unsafe { std::slice::from_raw_parts_mut(self.base, ARENA) }
    }
    #[inline]
    pub fn r8(&self, off: usize) -> u8 {
        debug_assert!(off < ARENA);
        // SAFETY : toutes les positions viennent des tables, dans l'arène.
        unsafe { *self.base.add(off) }
    }
    #[inline]
    pub fn r16(&self, off: usize) -> u16 {
        debug_assert!(off + 1 < ARENA);
        // SAFETY : voir `r8`.
        unsafe { (self.base.add(off) as *const u16).read_unaligned() }
    }
    #[inline]
    pub fn r32(&self, off: usize) -> u32 {
        debug_assert!(off + 3 < ARENA);
        // SAFETY : voir `r8`.
        unsafe { (self.base.add(off) as *const u32).read_unaligned() }
    }
    pub fn rd(&self, off: usize, size: u32) -> u32 {
        match size {
            1 => self.r8(off) as u32,
            2 => self.r16(off) as u32,
            _ => self.r32(off),
        }
    }
    /// Écriture brute, sans suivi du code.
    pub fn wr(&mut self, off: usize, size: u32, v: u32) {
        let b = self.bytes_mut();
        match size {
            1 => b[off] = v as u8,
            2 => b[off..off + 2].copy_from_slice(&(v as u16).to_le_bytes()),
            _ => b[off..off + 4].copy_from_slice(&v.to_le_bytes()),
        }
    }

    // --- Tables de pages ---

    /// Page de l'ARM9 sans les TCM : (lecture, écriture, écriture 8 bits, code).
    fn base9(&self, page: u32) -> [u32; 4] {
        let a = page << PAGE_BITS;
        match a >> 24 {
            2 => [MAIN + (a & (MAIN_SIZE - 1)); 4],
            3 => {
                let o = match self.wramcnt & 3 {
                    0 => SWRAM + (a & 0x7FFF),
                    1 => SWRAM + 0x4000 + (a & 0x3FFF),
                    2 => SWRAM + (a & 0x3FFF),
                    _ => return [SLOW; 4],
                };
                [o; 4]
            }
            6 => {
                let (z, p) = self.vram9(a);
                let m = z.masks[p];
                if m.count_ones() == 1 {
                    // Les écritures de 8 bits n'ont pas d'effet sur la VRAM.
                    [z.at[p], z.at[p], SLOW, z.at[p]]
                } else {
                    [SLOW; 4]
                }
            }
            0xFF if a >= 0xFFFF_0000 && a & 0xFFFF < 0x4000 => [BIOS9, SLOW, SLOW, BIOS9],
            _ => [SLOW; 4],
        }
    }
    /// Zone de VRAM vue par l'ARM9 et page dans cette zone.
    pub fn vram9(&self, a: u32) -> (&Zone, usize) {
        let z = match a >> 21 & 7 {
            0 => &self.abg,
            1 => &self.bbg,
            2 => &self.aobj,
            3 => &self.bobj,
            _ => &self.lcdc,
        };
        (z, (a >> PAGE_BITS) as usize & (z.at.len() - 1))
    }
    pub fn itcm_hit(&self, a: u32) -> bool {
        a < self.itcm_size
    }
    pub fn dtcm_hit(&self, a: u32) -> bool {
        self.dtcm_size != 0 && a & !(self.dtcm_size - 1) == self.dtcm_base
    }
    fn map9(&self, page: u32) -> [u32; 4] {
        let a = page << PAGE_BITS;
        let mut e = self.base9(page);
        // DTCM : données seulement.
        if self.dtcm_size != 0 {
            let end = self.dtcm_base as u64 + self.dtcm_size as u64;
            if (a as u64) < end && a as u64 + PAGE as u64 > self.dtcm_base as u64 {
                let load_mode = self.cp15_ctl & 1 << 17 != 0;
                let o = if self.dtcm_size >= PAGE { DTCM + (a & 0x3FFF) } else { SLOW };
                if !load_mode {
                    e[0] = o;
                } else if o == SLOW {
                    e[0] = SLOW;
                }
                e[1] = o;
                e[2] = o;
            }
        }
        if a < self.itcm_size {
            let o = if self.itcm_size >= PAGE { ITCM + (a & 0x7FFF) } else { SLOW };
            let load_mode = self.cp15_ctl & 1 << 19 != 0;
            if !load_mode {
                e[0] = o;
                e[3] = o;
            }
            e[1] = o;
            e[2] = o;
        }
        e
    }
    fn map7(&self, page: u32) -> [u32; 4] {
        let a = page << PAGE_BITS;
        match a >> 24 {
            0 if a < 0x4000 => [BIOS7, SLOW, SLOW, BIOS7],
            2 => [MAIN + (a & (MAIN_SIZE - 1)); 4],
            3 if a & 0x80_0000 != 0 => [WRAM7 + (a & 0xFFFF); 4],
            3 => {
                let o = match self.wramcnt & 3 {
                    0 => WRAM7 + (a & 0xFFFF),
                    1 => SWRAM + (a & 0x3FFF),
                    2 => SWRAM + 0x4000 + (a & 0x3FFF),
                    _ => SWRAM + (a & 0x7FFF),
                };
                [o; 4]
            }
            6 => {
                let p = (a >> PAGE_BITS & 15) as usize;
                if self.arm7.masks[p].count_ones() == 1 {
                    [self.arm7.at[p]; 4]
                } else {
                    [SLOW; 4]
                }
            }
            _ => [SLOW; 4],
        }
    }
    pub fn rebuild(&mut self, cpu: usize, from: u32, to: u32) {
        for p in from..to {
            let e = if cpu == 0 { self.map9(p) } else { self.map7(p) };
            for (k, &v) in e.iter().enumerate() {
                self.maps[cpu][k][p as usize] = v;
            }
        }
        self.remapped = true;
    }
    fn rebuild_area(&mut self, cpu: usize, top: u32) {
        self.rebuild(cpu, top << 10, (top + 1) << 10);
    }
    pub fn set_wramcnt(&mut self, v: u8) {
        if self.wramcnt != v & 3 {
            self.wramcnt = v & 3;
            self.rebuild_area(0, 3);
            self.rebuild_area(1, 3);
        }
    }
    pub fn set_vramcnt(&mut self, bank: usize, v: u8) {
        if self.vramcnt[bank] != v {
            self.vramcnt[bank] = v;
            self.update_vram();
            self.rebuild_area(0, 6);
            self.rebuild_area(1, 6);
        }
    }
    /// Contrôle de CP15 : TCM actives, taille et adresse.
    pub fn update_tcm(&mut self) {
        let old = (self.itcm_size, self.dtcm_base, self.dtcm_size);
        self.itcm_size = if self.cp15_ctl & 1 << 18 != 0 { tcm_size(self.itcm_reg) } else { 0 };
        self.dtcm_size = if self.cp15_ctl & 1 << 16 != 0 { tcm_size(self.dtcm_reg) } else { 0 };
        self.dtcm_base = if self.dtcm_size != 0 { self.dtcm_reg & 0xFFFF_F000 & !(self.dtcm_size - 1) } else { 0 };
        let pages = |size: u32| (size >> PAGE_BITS).max(1);
        let top = pages(old.0).max(pages(self.itcm_size));
        self.rebuild(0, 0, top);
        for (b, s) in [(old.1, old.2), (self.dtcm_base, self.dtcm_size)] {
            if s != 0 {
                let p = b >> PAGE_BITS;
                self.rebuild(0, p, (p + pages(s)).min(1 << 18));
            }
        }
    }

    /// Répartition des banques de VRAM d'après VRAMCNT.
    fn update_vram(&mut self) {
        for z in [
            &mut self.abg, &mut self.aobj, &mut self.bbg, &mut self.bobj, &mut self.lcdc, &mut self.arm7, &mut self.tex, &mut self.texpal,
            &mut self.abgext, &mut self.bbgext, &mut self.aobjext, &mut self.bobjext,
        ] {
            z.clear();
        }
        for b in 0..9 {
            let c = self.vramcnt[b];
            if c & 0x80 == 0 {
                continue;
            }
            let ofs = (c >> 3 & 3) as u32;
            let fg = (ofs & 1) + (ofs & 2) * 2;
            let mut span = |z: &mut Zone, from: u32, n: u32| (from..from + n).for_each(|p| z.add(p, b));
            let mst = c & if b < 2 || b > 6 { 3 } else { 7 };
            match (b, mst) {
                (_, 0) => span(&mut self.lcdc, LCDC[b] >> PAGE_BITS, BANKS[b].1 >> PAGE_BITS),
                (0..=3, 1) => span(&mut self.abg, ofs * 8, 8),
                (0 | 1, 2) => span(&mut self.aobj, (ofs & 1) * 8, 8),
                (0..=3, 3) => span(&mut self.tex, ofs * 8, 8),
                (2 | 3, 2) => span(&mut self.arm7, (ofs & 1) * 8, 8),
                (2, 4) => span(&mut self.bbg, 0, 8),
                (3, 4) => span(&mut self.bobj, 0, 8),
                (4, 1) => span(&mut self.abg, 0, 4),
                (4, 2) => span(&mut self.aobj, 0, 4),
                (4, 3) => span(&mut self.texpal, 0, 4),
                (4, 4) => span(&mut self.abgext, 0, 2),
                (5 | 6, 1) => {
                    span(&mut self.abg, fg, 1);
                    span(&mut self.abg, fg + 2, 1);
                }
                (5 | 6, 2) => {
                    span(&mut self.aobj, fg, 1);
                    span(&mut self.aobj, fg + 2, 1);
                }
                (5 | 6, 3) => span(&mut self.texpal, fg, 1),
                (5 | 6, 4) => span(&mut self.abgext, ofs & 1, 1),
                (5 | 6, 5) => span(&mut self.aobjext, 0, 1),
                (7, 1) => {
                    span(&mut self.bbg, 0, 2);
                    span(&mut self.bbg, 4, 2);
                }
                (7, 2) => span(&mut self.bbgext, 0, 2),
                (8, 1) => {
                    span(&mut self.bbg, 2, 2);
                    span(&mut self.bbg, 6, 2);
                }
                (8, 2) => span(&mut self.bobj, 0, 8),
                (8, 3) => span(&mut self.bobjext, 0, 1),
                _ => {}
            }
        }
        for z in [
            &mut self.abg, &mut self.aobj, &mut self.bbg, &mut self.bobj, &mut self.lcdc, &mut self.arm7, &mut self.tex, &mut self.texpal,
            &mut self.abgext, &mut self.bbgext, &mut self.aobjext, &mut self.bobjext,
        ] {
            z.finish();
        }
    }
    /// VRAM à plusieurs banques sur la même page : lecture (OU) et écriture dans toutes.
    pub fn zone_read(&self, masks: u16, page: usize, a: u32, size: u32) -> u32 {
        (0..9).filter(|b| masks >> b & 1 != 0).fold(0, |v, b| v | self.rd((place(b, page as u32) + (a & (PAGE - 1))) as usize, size))
    }
    pub fn zone_targets(masks: u16, page: usize, a: u32) -> impl Iterator<Item = usize> {
        (0..9).filter(move |b| masks >> b & 1 != 0).map(move |b| (place(b, page as u32) + (a & (PAGE - 1))) as usize)
    }
}

fn tcm_size(reg: u32) -> u32 {
    let n = reg >> 1 & 31;
    if n >= 22 {
        0x8000_0000
    } else {
        (512u32 << n).max(512)
    }
}
