//! Espace d'adressage : table de 2^20 pages vers la mémoire vive (accès directs du code traduit), le reste
//! vers les périphériques. Une page physique qui contient du code traduit perd son accès direct en
//! écriture : les écritures passent par `write`, qui les compare aux lignes de 64 octets occupées par du code.
use super::{Stop, EXC_PF, R};

pub const PAGE: usize = 4096;
/// Table de pages : page physique dans les 20 bits hauts ; bits bas : droits.
pub const P_PRESENT: u32 = 1;
pub const P_WRITE: u32 = 2;

/// Périphériques : adresses sans mémoire vive, et ports d'entrée-sortie.
pub trait Device {
    /// None : rien à cette adresse (faute de page).
    fn read(&mut self, addr: u32, size: u32) -> Option<u32>;
    fn write(&mut self, addr: u32, size: u32, v: u32) -> bool;
    fn port_in(&mut self, port: u16, size: u32) -> u32;
    fn port_out(&mut self, port: u16, size: u32, v: u32);
    /// Accès à une page physique gardée : le périphérique y ramène ce qu'il tenait ailleurs.
    fn guard_hit(&mut self, _page: u32) {}
    /// Changements de garde demandés : (première page physique, nombre, gardée).
    fn guard_changes(&mut self, _out: &mut Vec<(u32, u32, bool)>) {}
}

pub struct NoDevice;
impl Device for NoDevice {
    fn read(&mut self, _: u32, _: u32) -> Option<u32> {
        None
    }
    fn write(&mut self, _: u32, _: u32, _: u32) -> bool {
        false
    }
    fn port_in(&mut self, port: u16, _: u32) -> u32 {
        (port as u32).wrapping_mul(0x0101_0101)
    }
    fn port_out(&mut self, _: u16, _: u32, _: u32) {}
}

/// Accès notés pendant la vérification d'un bloc.
#[derive(Default)]
pub struct Log {
    /// Octets écrits : (adresse physique, ancienne valeur).
    pub writes: Vec<(u32, u8)>,
    /// Accès aux périphériques : (adresse ou port | 1 << 32, taille, valeur, écriture).
    pub io: Vec<(u64, u32, u32, bool)>,
    /// Rejeu : les accès aux périphériques viennent de `io`.
    pub replay: Option<usize>,
    pub diverged: bool,
}

pub struct Mem {
    pub ram: Box<[u8]>,
    pub rd: Box<[usize]>,
    pub wr: Box<[usize]>,
    pub pt: Box<[u32]>,
    /// Pages virtuelles de chaque page physique (alias compris).
    rev: Vec<Vec<u32>>,
    /// Lignes de 64 octets qui contiennent du code traduit, par page physique.
    pub code: Vec<u64>,
    pub dev: Box<dyn Device>,
    /// Écriture sur du code permise (instruction refaite seule) : les pages touchées s'ajoutent à `dirty`.
    pub smc_ok: bool,
    /// Pages physiques de code à oublier (page, lignes).
    pub dirty: Vec<(u32, u64)>,
    pub log: Option<Log>,
    /// Aucun accès direct (vérification : tout passe par `read`/`write`).
    pub no_direct: bool,
    /// Pages physiques gardées (compte) : leur contenu à jour est chez un périphérique (surfaces du processeur
    /// graphique). Sans accès direct ; le premier accès le fait revenir (`Device::guard_hit`).
    guard: Box<[u8]>,
    guarded: usize,
    guard_tmp: Vec<(u32, u32, bool)>,
}

impl Mem {
    pub fn new(ram: usize) -> Mem {
        assert!(ram % PAGE == 0);
        Mem {
            ram: vec![0; ram].into_boxed_slice(),
            rd: vec![0; 1 << 20].into_boxed_slice(),
            wr: vec![0; 1 << 20].into_boxed_slice(),
            pt: vec![0; 1 << 20].into_boxed_slice(),
            rev: vec![Vec::new(); ram / PAGE],
            code: vec![0; ram / PAGE],
            dev: Box::new(NoDevice),
            smc_ok: false,
            dirty: Vec::new(),
            log: None,
            no_direct: false,
            guard: vec![0; ram / PAGE].into_boxed_slice(),
            guarded: 0,
            guard_tmp: Vec::new(),
        }
    }

    /// Projette `pages` pages physiques à partir de `phys` sur `virt`.
    pub fn map(&mut self, virt: u32, phys: u32, pages: usize, write: bool) {
        for i in 0..pages {
            let vp = ((virt as usize >> 12) + i) & 0xF_FFFF;
            let pp = (phys as usize >> 12) + i;
            self.unmap_page(vp);
            if pp >= self.rev.len() {
                continue;
            }
            self.pt[vp] = (pp as u32) << 12 | P_PRESENT | if write { P_WRITE } else { 0 };
            self.rev[pp].push(vp as u32);
            self.refresh(vp);
        }
    }
    fn unmap_page(&mut self, vp: usize) {
        let e = self.pt[vp];
        if e & P_PRESENT != 0 {
            self.rev[(e >> 12) as usize].retain(|&v| v != vp as u32);
        }
        self.pt[vp] = 0;
        self.rd[vp] = 0;
        self.wr[vp] = 0;
    }
    pub fn unmap(&mut self, virt: u32, pages: usize) {
        for i in 0..pages {
            self.unmap_page(((virt as usize >> 12) + i) & 0xF_FFFF);
        }
    }
    pub fn protect(&mut self, virt: u32, pages: usize, write: bool) {
        for i in 0..pages {
            let vp = ((virt as usize >> 12) + i) & 0xF_FFFF;
            if self.pt[vp] & P_PRESENT != 0 {
                self.pt[vp] = self.pt[vp] & !P_WRITE | if write { P_WRITE } else { 0 };
                self.refresh(vp);
            }
        }
    }
    fn refresh(&mut self, vp: usize) {
        let e = self.pt[vp];
        let (mut r, mut w) = (0, 0);
        if e & P_PRESENT != 0 && !self.no_direct && self.guard[(e >> 12) as usize] == 0 {
            let host = (self.ram.as_ptr() as usize + (e & !0xFFF) as usize).wrapping_sub(vp << 12);
            r = host;
            if e & P_WRITE != 0 && self.code[(e >> 12) as usize] == 0 {
                w = host;
            }
        }
        self.rd[vp] = r;
        self.wr[vp] = w;
    }
    pub fn set_direct(&mut self, on: bool) {
        self.no_direct = !on;
        for vp in 0..1 << 20 {
            if self.pt[vp] & P_PRESENT != 0 {
                self.refresh(vp);
            }
        }
    }
    /// Gardes demandées par le périphérique reportées sur les pages.
    pub fn sync_guards(&mut self) {
        let mut v = std::mem::take(&mut self.guard_tmp);
        self.dev.guard_changes(&mut v);
        for (page, n, on) in v.drain(..) {
            for p in page as usize..((page + n) as usize).min(self.guard.len()) {
                let was = self.guard[p];
                self.guard[p] = if on { was.saturating_add(1) } else { was.saturating_sub(1) };
                if (was == 0) != (self.guard[p] == 0) {
                    if was == 0 {
                        self.guarded += 1;
                    } else {
                        self.guarded -= 1;
                    }
                    for i in 0..self.rev[p].len() {
                        let vp = self.rev[p][i] as usize;
                        self.refresh(vp);
                    }
                }
            }
        }
        self.guard_tmp = v;
    }
    /// Accès à l'adresse physique `p` : si sa page est gardée, son contenu revient d'abord.
    #[inline]
    fn touch(&mut self, p: u32) {
        if self.guarded != 0 && self.guard[(p >> 12) as usize] != 0 {
            self.dev.guard_hit(p >> 12);
            self.sync_guards();
        }
    }
    /// Accès direct du système à [phys, phys + len) : pages gardées ramenées d'abord.
    pub fn touch_range(&mut self, phys: u32, len: u32) {
        if self.guarded == 0 || len == 0 {
            return;
        }
        for page in phys >> 12..=(phys + len - 1) >> 12 {
            self.touch(page << 12);
        }
    }
    /// Adresse physique d'une adresse virtuelle présente.
    #[inline]
    pub fn phys(&self, addr: u32) -> Option<u32> {
        let e = self.pt[(addr >> 12) as usize];
        (e & P_PRESENT != 0).then_some((e & !0xFFF) | (addr & 0xFFF))
    }
    /// Note que [phys, phys + len) contient du code traduit.
    pub fn mark_code(&mut self, phys: u32, len: u32) {
        let (mut a, end) = (phys & !63, phys + len);
        while a < end {
            let p = (a >> 12) as usize;
            let fresh = self.code[p] == 0;
            self.code[p] |= 1 << ((a >> 6) & 63);
            if fresh {
                for i in 0..self.rev[p].len() {
                    let vp = self.rev[p][i] as usize;
                    self.refresh(vp);
                }
            }
            a += 64;
        }
    }
    /// Plus de code traduit dans la page physique.
    pub fn clear_code(&mut self, page: u32) {
        self.code[page as usize] = 0;
        for i in 0..self.rev[page as usize].len() {
            let vp = self.rev[page as usize][i] as usize;
            self.refresh(vp);
        }
    }

    /// Faute de page : adresse et code d'erreur gardés par l'appelant (`Cpu::fault_addr`).
    #[inline]
    fn page(&self, addr: u32, write: bool) -> Option<u32> {
        let e = self.pt[(addr >> 12) as usize];
        if e & P_PRESENT == 0 || (write && e & P_WRITE == 0) {
            return None;
        }
        Some((e & !0xFFF) | (addr & 0xFFF))
    }

    /// Lecture de `size` (1, 2, 4) octets ; Err : adresse fautive.
    pub fn read(&mut self, addr: u32, size: u32) -> Result<u32, u32> {
        if (addr & 0xFFF) + size <= 0x1000 {
            if let Some(p) = self.page(addr, false) {
                self.touch(p);
                let p = p as usize;
                let r = &self.ram;
                return Ok(match size {
                    1 => r[p] as u32,
                    2 => u16::from_le_bytes([r[p], r[p + 1]]) as u32,
                    _ => u32::from_le_bytes([r[p], r[p + 1], r[p + 2], r[p + 3]]),
                });
            }
            return self.dev_read(addr, size);
        }
        let mut v = 0;
        for i in 0..size {
            let a = addr.wrapping_add(i);
            let b = match self.page(a, false) {
                Some(p) => {
                    self.touch(p);
                    self.ram[p as usize] as u32
                }
                None => self.dev_read(a, 1)?,
            };
            v |= b << (8 * i);
        }
        Ok(v)
    }
    fn dev_read(&mut self, addr: u32, size: u32) -> Result<u32, u32> {
        if let Some(l) = self.log.as_mut() {
            if let Some(i) = l.replay {
                return match l.io.get(i) {
                    Some(&(a, s, v, false)) if a == addr as u64 && s == size => {
                        l.replay = Some(i + 1);
                        Ok(v)
                    }
                    _ => {
                        l.diverged |= i < l.io.len();
                        Err(addr)
                    }
                };
            }
        }
        if self.pt[(addr >> 12) as usize] & P_PRESENT != 0 {
            return Err(addr);
        }
        let v = self.dev.read(addr, size).ok_or(addr)?;
        if let Some(l) = self.log.as_mut() {
            l.io.push((addr as u64, size, v, false));
        }
        Ok(v)
    }
    /// Écriture possible sur toute l'étendue (instructions qui écrivent plusieurs mots).
    pub fn check_write(&mut self, addr: u32, len: u32) -> Result<(), u32> {
        let mut a = addr;
        loop {
            if self.page(a, true).is_none() && self.pt[(a >> 12) as usize] & P_PRESENT != 0 {
                return Err(a);
            }
            let next = (a | 0xFFF).wrapping_add(1);
            if next.wrapping_sub(addr) >= len || next == 0 {
                return Ok(());
            }
            a = next;
        }
    }
    pub fn write(&mut self, addr: u32, size: u32, v: u32) -> Result<(), WriteStop> {
        let single = (addr & 0xFFF) + size <= 0x1000;
        if single {
            let Some(p) = self.page(addr, true) else { return self.dev_write(addr, size, v) };
            self.code_hit(p, size)?;
            self.put(p, size, v);
            return Ok(());
        }
        // À cheval sur deux pages : les deux vérifiées avant d'écrire.
        for i in [0, size - 1] {
            let a = addr.wrapping_add(i);
            match self.page(a, true) {
                Some(p) => self.code_hit(p & !0xF | if i == 0 { p & 0xF } else { 0 }, 1)?,
                None if self.pt[(a >> 12) as usize] & P_PRESENT != 0 => return Err(WriteStop::Fault(a)),
                None => {}
            }
        }
        for i in 0..size {
            let a = addr.wrapping_add(i);
            match self.page(a, true) {
                Some(p) => {
                    self.code_hit(p, 1)?;
                    self.put(p, 1, v >> (8 * i) & 0xFF)
                }
                None => self.dev_write(a, 1, v >> (8 * i) & 0xFF)?,
            }
        }
        Ok(())
    }
    #[inline]
    fn code_hit(&mut self, p: u32, size: u32) -> Result<(), WriteStop> {
        let c = self.code[(p >> 12) as usize];
        if c != 0 {
            let lines = (1u64 << ((p >> 6) & 63)) | (1u64 << (((p + size - 1) >> 6) & 63));
            if c & lines != 0 {
                if !self.smc_ok {
                    return Err(WriteStop::Smc);
                }
                self.dirty.push((p >> 12, lines));
            }
        }
        Ok(())
    }
    #[inline]
    fn put(&mut self, p: u32, size: u32, v: u32) {
        self.touch(p);
        if let Some(l) = self.log.as_mut() {
            for i in 0..size {
                l.writes.push((p + i, self.ram[(p + i) as usize]));
            }
        }
        let p = p as usize;
        self.ram[p..p + size as usize].copy_from_slice(&v.to_le_bytes()[..size as usize]);
    }
    fn dev_write(&mut self, addr: u32, size: u32, v: u32) -> Result<(), WriteStop> {
        if let Some(l) = self.log.as_mut() {
            if let Some(i) = l.replay {
                return match l.io.get(i) {
                    Some(&(a, s, w, true)) if a == addr as u64 && s == size && w == v => {
                        l.replay = Some(i + 1);
                        Ok(())
                    }
                    _ => {
                        l.diverged |= i < l.io.len();
                        Err(WriteStop::Fault(addr))
                    }
                };
            }
        }
        if self.pt[(addr >> 12) as usize] & P_PRESENT != 0 || !self.dev.write(addr, size, v) {
            return Err(WriteStop::Fault(addr));
        }
        self.sync_guards();
        if let Some(l) = self.log.as_mut() {
            l.io.push((addr as u64, size, v, true));
        }
        Ok(())
    }
    pub fn port_in(&mut self, port: u16, size: u32) -> u32 {
        if let Some(l) = self.log.as_mut() {
            if let Some(i) = l.replay {
                l.replay = Some(i + 1);
                return l.io.get(i).map_or(0, |x| x.2);
            }
        }
        let v = self.dev.port_in(port, size);
        if let Some(l) = self.log.as_mut() {
            l.io.push((1 << 32 | port as u64, size, v, false));
        }
        v
    }
    pub fn port_out(&mut self, port: u16, size: u32, v: u32) {
        if let Some(l) = self.log.as_mut() {
            if let Some(i) = l.replay {
                l.replay = Some(i + 1);
                l.diverged |= l.io.get(i) != Some(&(1 << 32 | port as u64, size, v, true));
                return;
            }
            l.io.push((1 << 32 | port as u64, size, v, true));
        }
        self.dev.port_out(port, size, v);
    }

    // Accès du système (HLE), sans faute : rien hors de la mémoire projetée.
    pub fn r8(&mut self, a: u32) -> u32 {
        self.read(a, 1).unwrap_or(0)
    }
    pub fn r16(&mut self, a: u32) -> u32 {
        self.read(a, 2).unwrap_or(0)
    }
    pub fn r32(&mut self, a: u32) -> u32 {
        self.read(a, 4).unwrap_or(0)
    }
    fn sys_write(&mut self, a: u32, size: u32, v: u32) {
        let old = std::mem::replace(&mut self.smc_ok, true);
        let _ = self.write(a, size, v);
        self.smc_ok = old;
    }
    pub fn w8(&mut self, a: u32, v: u32) {
        self.sys_write(a, 1, v)
    }
    pub fn w16(&mut self, a: u32, v: u32) {
        self.sys_write(a, 2, v)
    }
    pub fn w32(&mut self, a: u32, v: u32) {
        self.sys_write(a, 4, v)
    }
    pub fn w64(&mut self, a: u32, v: u64) {
        self.w32(a, v as u32);
        self.w32(a.wrapping_add(4), (v >> 32) as u32);
    }
    pub fn bytes(&mut self, a: u32, n: usize) -> Vec<u8> {
        (0..n as u32).map(|i| self.r8(a.wrapping_add(i)) as u8).collect()
    }
    pub fn put_bytes(&mut self, a: u32, d: &[u8]) {
        let mut i = 0;
        while i < d.len() {
            let at = a.wrapping_add(i as u32);
            let n = (4096 - (at as usize & 0xFFF)).min(d.len() - i);
            match self.page(at, false) {
                Some(p) => {
                    self.touch(p);
                    let c = self.code[(p >> 12) as usize];
                    if c != 0 {
                        self.dirty.push((p >> 12, c));
                    }
                    self.ram[p as usize..p as usize + n].copy_from_slice(&d[i..i + n]);
                }
                None => {}
            }
            i += n;
        }
    }
}

pub enum WriteStop {
    Fault(u32),
    Smc,
}

impl super::Cpu {
    #[inline]
    pub fn rd8(&mut self, a: u32) -> R<u32> {
        self.rd_n(a, 1)
    }
    #[inline]
    pub fn rd16(&mut self, a: u32) -> R<u32> {
        self.rd_n(a, 2)
    }
    #[inline]
    pub fn rd32(&mut self, a: u32) -> R<u32> {
        self.rd_n(a, 4)
    }
    pub fn rd64(&mut self, a: u32) -> R<u64> {
        Ok(self.rd32(a)? as u64 | (self.rd32(a.wrapping_add(4))? as u64) << 32)
    }
    pub fn rd_n(&mut self, a: u32, size: u32) -> R<u32> {
        self.mem.read(a, size).map_err(|f| {
            self.fault_addr = f;
            self.fault_err = 0;
            Stop::Fault(EXC_PF)
        })
    }
    pub fn wr_n(&mut self, a: u32, size: u32, v: u32) -> R<()> {
        let v = if size == 4 { v } else { v & ((1 << (8 * size)) - 1) };
        self.mem.write(a, size, v).map_err(|w| match w {
            WriteStop::Fault(f) => {
                self.fault_addr = f;
                self.fault_err = 2;
                Stop::Fault(EXC_PF)
            }
            WriteStop::Smc => Stop::Smc,
        })
    }
    pub fn wr8(&mut self, a: u32, v: u32) -> R<()> {
        self.wr_n(a, 1, v)
    }
    pub fn wr16(&mut self, a: u32, v: u32) -> R<()> {
        self.wr_n(a, 2, v)
    }
    pub fn wr32(&mut self, a: u32, v: u32) -> R<()> {
        self.wr_n(a, 4, v)
    }
    /// Écritures de plusieurs mots : code touché et droits vérifiés avant la première.
    pub fn pre_write(&mut self, a: u32, len: u32) -> R<()> {
        if let Err(f) = self.mem.check_write(a, len) {
            self.fault_addr = f;
            self.fault_err = 2;
            return Err(Stop::Fault(EXC_PF));
        }
        if !self.mem.smc_ok {
            let mut at = a;
            while at.wrapping_sub(a) < len {
                if let Some(p) = self.mem.phys(at) {
                    if self.mem.code[(p >> 12) as usize] >> ((p >> 6) & 63) & 1 != 0 {
                        return Err(Stop::Smc);
                    }
                }
                at = (at | 63).wrapping_add(1);
                if at == 0 {
                    break;
                }
            }
        }
        Ok(())
    }
    pub fn wr64(&mut self, a: u32, v: u64) -> R<()> {
        if a & 0xFFF > 0xFF8 || self.mem.code_page(a) {
            self.pre_write(a, 8)?;
        }
        self.wr32(a, v as u32)?;
        self.wr32(a.wrapping_add(4), (v >> 32) as u32)
    }
    pub fn wr_bytes(&mut self, a: u32, d: &[u8]) -> R<()> {
        self.pre_write(a, d.len() as u32)?;
        let mut i = 0;
        while i + 4 <= d.len() {
            self.wr32(a.wrapping_add(i as u32), u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]))?;
            i += 4;
        }
        while i < d.len() {
            self.wr8(a.wrapping_add(i as u32), d[i] as u32)?;
            i += 1;
        }
        Ok(())
    }
    pub fn rd_bytes(&mut self, a: u32, n: u32) -> R<Vec<u8>> {
        (0..n).map(|i| self.rd8(a.wrapping_add(i)).map(|v| v as u8)).collect()
    }
}

impl Mem {
    fn code_page(&self, a: u32) -> bool {
        self.phys(a).is_some_and(|p| self.code[(p >> 12) as usize] != 0)
    }
}
