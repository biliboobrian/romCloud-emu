//! Mémoire vue des programmes (adresses effectives, gros-boutiste) : zone du système, code, MEM2, MEM1, zone de
//! premier plan, cache verrouillé. Chaque zone est d'un seul tenant chez l'hôte.
use crate::ppc::Area;

/// Système : talons des fonctions importées, piles et objets du noyau simulé (et programmes ELF du Homebrew Launcher).
pub const SYS: u32 = 0x0080_0000;
pub const SYS_LEN: u32 = 0x0180_0000;
pub const CODE: u32 = 0x0200_0000;
pub const CODE_LEN: u32 = 0x0E00_0000;
pub const MEM2: u32 = 0x1000_0000;
pub const MEM2_LEN: u32 = 0x4000_0000;
pub const FG: u32 = 0xE000_0000;
pub const FG_LEN: u32 = 0x0400_0000;
pub const MEM1: u32 = 0xF400_0000;
pub const MEM1_LEN: u32 = 0x0200_0000;
pub const LC: u32 = 0xFFC0_0000;
pub const LC_LEN: u32 = 0x2_0000;

pub struct Mem {
    /// Adresse de l'hôte moins adresse effective, par tranche de 8 Mo (0 : rien).
    base: Vec<usize>,
    zones: Vec<(u32, u32, Vec<u8>)>,
    /// Destination des accès hors de la mémoire.
    waste: Box<[u8; 64]>,
    pub bad: u64,
}

impl Mem {
    pub fn new() -> Mem {
        let mut m = Mem { base: vec![0; 512], zones: Vec::new(), waste: Box::new([0; 64]), bad: 0 };
        for (a, n) in [(SYS, SYS_LEN), (CODE, CODE_LEN), (MEM2, MEM2_LEN), (FG, FG_LEN), (MEM1, MEM1_LEN), (LC, LC_LEN)] {
            let v = vec![0u8; n as usize + 64];
            let p = v.as_ptr() as usize;
            for i in (a >> 23)..=((a + (n - 1)) >> 23) {
                m.base[i as usize] = p.wrapping_sub(a as usize);
            }
            m.zones.push((a, n, v));
        }
        m
    }
    pub fn areas(&mut self) -> Vec<Area> {
        self.zones.iter_mut().map(|z| Area { pa: z.0, len: z.1, ptr: z.2.as_mut_ptr() }).collect()
    }
    /// Pointeur de l'hôte, si `n` octets y tiennent.
    pub fn ptr(&self, ea: u32, n: u32) -> Option<*mut u8> {
        let b = self.base[(ea >> 23) as usize];
        if b == 0 {
            return None;
        }
        for z in &self.zones {
            let o = ea.wrapping_sub(z.0);
            if o < z.1 {
                return (n <= z.1 - o).then(|| b.wrapping_add(ea as usize) as *mut u8);
            }
        }
        None
    }
    /// Octets disponibles à partir de `ea`.
    pub fn room(&self, ea: u32) -> u32 {
        self.zones.iter().find(|z| ea.wrapping_sub(z.0) < z.1).map_or(0, |z| z.1 - (ea - z.0))
    }
    #[inline]
    fn at(&self, ea: u32, n: u32) -> *mut u8 {
        match self.ptr(ea, n) {
            Some(p) => p,
            None => self.waste.as_ptr() as *mut u8,
        }
    }
    pub fn r8(&self, a: u32) -> u8 {
        unsafe { *self.at(a, 1) }
    }
    pub fn r16(&self, a: u32) -> u16 {
        unsafe { u16::from_be(std::ptr::read_unaligned(self.at(a, 2) as *const u16)) }
    }
    pub fn r32(&self, a: u32) -> u32 {
        unsafe { u32::from_be(std::ptr::read_unaligned(self.at(a, 4) as *const u32)) }
    }
    pub fn r64(&self, a: u32) -> u64 {
        (self.r32(a) as u64) << 32 | self.r32(a + 4) as u64
    }
    pub fn rf(&self, a: u32) -> f32 {
        f32::from_bits(self.r32(a))
    }
    pub fn w8(&self, a: u32, v: u8) {
        if let Some(p) = self.ptr(a, 1) {
            unsafe { *p = v }
        }
    }
    pub fn w16(&self, a: u32, v: u16) {
        if let Some(p) = self.ptr(a, 2) {
            unsafe { std::ptr::write_unaligned(p as *mut u16, v.to_be()) }
        }
    }
    pub fn w32(&self, a: u32, v: u32) {
        if let Some(p) = self.ptr(a, 4) {
            unsafe { std::ptr::write_unaligned(p as *mut u32, v.to_be()) }
        }
    }
    pub fn w64(&self, a: u32, v: u64) {
        self.w32(a, (v >> 32) as u32);
        self.w32(a + 4, v as u32);
    }
    pub fn wf(&self, a: u32, v: f32) {
        self.w32(a, v.to_bits())
    }
    /// Octets (vide si la zone ne tient pas en mémoire). La mémoire est partagée : ne pas garder au delà de l'appel.
    #[allow(clippy::mut_from_ref)]
    pub fn bytes(&self, a: u32, n: u32) -> &mut [u8] {
        match self.ptr(a, n) {
            Some(p) if n > 0 => unsafe { std::slice::from_raw_parts_mut(p, n as usize) },
            _ => &mut [],
        }
    }
    pub fn put(&self, a: u32, b: &[u8]) {
        let d = self.bytes(a, b.len() as u32);
        if d.len() == b.len() {
            d.copy_from_slice(b);
        }
    }
    pub fn fill(&self, a: u32, v: u8, n: u32) {
        let n = n.min(self.room(a));
        self.bytes(a, n).fill(v);
    }
    /// Copie (zones qui peuvent se recouvrir).
    pub fn copy(&self, dst: u32, src: u32, n: u32) {
        if let (Some(s), Some(d)) = (self.ptr(src, n), self.ptr(dst, n)) {
            unsafe { std::ptr::copy(s, d, n as usize) }
        }
    }
    pub fn cstr(&self, a: u32) -> Vec<u8> {
        let mut v = Vec::new();
        if a != 0 {
            while v.len() < 4096 {
                match self.r8(a + v.len() as u32) {
                    0 => break,
                    c => v.push(c),
                }
            }
        }
        v
    }
    pub fn str(&self, a: u32) -> String {
        String::from_utf8_lossy(&self.cstr(a)).into_owned()
    }
    pub fn put_str(&self, a: u32, s: &str, max: u32) {
        let b = s.as_bytes();
        let n = b.len().min(max.saturating_sub(1) as usize);
        self.put(a, &b[..n]);
        self.w8(a + n as u32, 0);
    }
}
