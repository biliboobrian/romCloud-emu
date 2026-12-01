//! Mémoire : plages, blocs, domaine de code, zones de sceClib.
use super::{err, Obj, F};
use crate::vita::Vita;
use std::collections::BTreeMap;

/// Plages d'une zone (adresse → taille).
pub struct Heap {
    base: u32,
    size: u32,
    used: BTreeMap<u32, u32>,
}
impl Heap {
    pub fn new(base: u32, size: u32) -> Heap {
        Heap { base, size, used: BTreeMap::new() }
    }
    fn round(n: u32) -> u32 {
        n.saturating_add(0xFFF) & !0xFFF
    }
    fn gap(&self, at: u32, n: u32) -> bool {
        if at < self.base || (at - self.base) as u64 + n as u64 > self.size as u64 {
            return false;
        }
        let before = self.used.range(..=at).next_back().is_none_or(|(&a, &s)| a + s <= at);
        before && self.used.range(at..).next().is_none_or(|(&a, _)| a as u64 >= at as u64 + n as u64)
    }
    pub fn alloc_at(&mut self, at: u32, n: u32) -> Option<u32> {
        let n = Self::round(n);
        (at & 0xFFF == 0 && self.gap(at, n)).then(|| {
            self.used.insert(at, n);
            at
        })
    }
    fn fit(&self, n: u32, align: u32) -> Option<u32> {
        let up = |a: u64| a.div_ceil(align as u64) * align as u64;
        let mut at = up(self.base as u64);
        for (&a, &s) in &self.used {
            if at + n as u64 <= a as u64 {
                break;
            }
            at = at.max(up(a as u64 + s as u64));
        }
        (at + n as u64 <= self.base as u64 + self.size as u64).then_some(at as u32)
    }
    pub fn alloc(&mut self, n: u32, align: u32) -> Option<u32> {
        let n = Self::round(n.max(1));
        let at = self.fit(n, align.max(0x1000))?;
        self.used.insert(at, n);
        Some(at)
    }
    /// Au plus haut de la zone.
    pub fn alloc_high(&mut self, n: u32) -> Option<u32> {
        let n = Self::round(n.max(1));
        let mut top = self.base as u64 + self.size as u64;
        for (&a, &s) in self.used.iter().rev() {
            if a as u64 + s as u64 + n as u64 <= top {
                break;
            }
            top = a as u64;
        }
        let at = top.checked_sub(n as u64)? as u32;
        self.alloc_at(at, n)
    }
    /// Petits blocs (mspace).
    fn alloc16(&mut self, n: u32, align: u32) -> Option<u32> {
        let n = n.max(1).checked_add(15)? & !15;
        let at = self.fit(n, align.max(16))?;
        self.used.insert(at, n);
        Some(at)
    }
    pub fn free(&mut self, at: u32) -> bool {
        self.used.remove(&at).is_some()
    }
    pub fn free_size(&self) -> u32 {
        self.size - self.used.values().sum::<u32>()
    }
}

pub struct Block {
    pub name: String,
    pub base: u32,
    pub size: u32,
    pub kind: u32,
    pub vm: bool,
}

impl Vita {
    fn heap_of(&mut self, a: u32) -> &mut Heap {
        if a >= crate::vita::CDRAM_BASE {
            &mut self.cdram
        } else if a >= crate::vita::PHY_BASE {
            &mut self.phy
        } else {
            &mut self.main
        }
    }
    pub fn alloc_block(&mut self, name: String, kind: u32, size: u32, align: u32, vm: bool) -> u32 {
        if size == 0 || size > crate::vita::SIZE {
            return err::ILLEGAL_SIZE;
        }
        // Famille du bloc : mémoire vidéo, contiguë, ou principale.
        let heap = match kind >> 20 {
            0x094 => &mut self.cdram,
            0x0C8 | 0x0D8 => &mut self.phy,
            _ => &mut self.main,
        };
        let Some(base) = heap.alloc(size, align) else { return err::NO_FREE_PHYSICAL };
        let size = (size + 0xFFF) & !0xFFF;
        // Contenu nul, comme le noyau le rend.
        self.mem.slice_mut(base, size).fill(0);
        self.add(Obj::Block(Block { name, base, size, kind, vm }))
    }
    fn block(&self, id: u32) -> Option<&Block> {
        match self.objs.get(&id) {
            Some(Obj::Block(b)) => Some(b),
            _ => None,
        }
    }
    pub fn free_block(&mut self, id: u32) -> u32 {
        let Some(b) = self.block(id) else { return err::INVALID_UID };
        let base = b.base;
        self.objs.remove(&id);
        self.heap_of(base).free(base);
        0
    }
    fn block_by_addr(&self, a: u32) -> Option<(u32, &Block)> {
        self.objs.iter().find_map(|(&id, o)| match o {
            Obj::Block(b) if a >= b.base && a - b.base < b.size => Some((id, b)),
            _ => None,
        })
    }
}

fn alloc(v: &mut Vita) -> u32 {
    let name = v.mem.cstr(v.a(0));
    let (kind, size, opt) = (v.a(1), v.a(2), v.a(3));
    let mut align = if kind >> 20 == 0x094 { 0x4_0000 } else { 0x1000 };
    if opt != 0 && v.mem.r32(opt + 4) & 4 != 0 {
        let a = v.mem.r32(opt + 8);
        if a.is_power_of_two() {
            align = align.max(a);
        }
    }
    v.alloc_block(name, kind, size, align, false)
}
fn alloc_vm(v: &mut Vita) -> u32 {
    let (name, size) = (v.mem.cstr(v.a(0)), v.a(1));
    v.alloc_block(name, 0x0C20_D060, size, 0x10_0000, true)
}
fn free(v: &mut Vita) -> u32 {
    let id = v.a(0);
    v.free_block(id)
}
fn base(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    match v.block(id) {
        Some(b) => {
            v.mem.w32(p, b.base);
            0
        }
        None => err::INVALID_UID,
    }
}
fn find(v: &mut Vita) -> u32 {
    v.block_by_addr(v.a(0)).map_or(err::BLOCK_ERROR, |b| b.0)
}
fn info(v: &mut Vita) -> u32 {
    // ByAddr : (adresse, structure) ; ByRange : (adresse, taille, structure).
    let a = v.a(0);
    let p = if v.mem.ok(v.a(1), 24) { v.a(1) } else { v.a(2) };
    let Some((_, b)) = v.block_by_addr(a) else { return err::BLOCK_ERROR };
    let x = [b.base, b.size, 0xD0, 6, b.kind];
    for (i, w) in x.iter().enumerate() {
        v.mem.w32(p + 4 + 4 * i as u32, *w);
    }
    0
}
fn free_size(v: &mut Vita) -> u32 {
    let p = v.a(0);
    for (i, w) in [v.main.free_size(), v.cdram.free_size(), v.phy.free_size()].into_iter().enumerate() {
        v.mem.w32(p + 4 + 4 * i as u32, w);
    }
    0
}
/// Synchronisation des caches : le code a pu changer.
fn sync_vm(v: &mut Vita) -> u32 {
    v.e.invalidate();
    0
}
fn zero(_: &mut Vita) -> u32 {
    0
}
fn model(_: &mut Vita) -> u32 {
    0x10000
}

// --- Zones de sceClib ---

fn ms_create(v: &mut Vita) -> u32 {
    let (b, n) = (v.a(0), v.a(1));
    if n < 4096 {
        return 0;
    }
    v.k.spaces.insert(b, Heap::new(b + 64, n - 64));
    b
}
fn ms_destroy(v: &mut Vita) -> u32 {
    let b = v.a(0);
    v.k.spaces.remove(&b);
    0
}
fn ms_do(v: &mut Vita, m: u32, n: u32, align: u32) -> u32 {
    let align = if align.is_power_of_two() { align } else { 16 };
    v.k.spaces.get_mut(&m).and_then(|h| h.alloc16(n, align)).unwrap_or(0)
}
fn ms_malloc(v: &mut Vita) -> u32 {
    let (m, n) = (v.a(0), v.a(1));
    ms_do(v, m, n, 16)
}
fn ms_calloc(v: &mut Vita) -> u32 {
    let (m, n) = (v.a(0), v.a(1).saturating_mul(v.a(2)));
    let a = ms_do(v, m, n, 16);
    if a != 0 {
        v.mem.slice_mut(a, n).fill(0);
    }
    a
}
fn ms_memalign(v: &mut Vita) -> u32 {
    let (m, al, n) = (v.a(0), v.a(1), v.a(2));
    ms_do(v, m, n, al)
}
fn ms_free(v: &mut Vita) -> u32 {
    let (m, p) = (v.a(0), v.a(1));
    if let Some(h) = v.k.spaces.get_mut(&m) {
        h.free(p);
    }
    0
}
fn ms_resize(v: &mut Vita, align: u32) -> u32 {
    let (m, p, n) = (v.a(0), v.a(1), v.a(2));
    let old = v.k.spaces.get(&m).and_then(|h| h.used.get(&p).copied()).unwrap_or(0);
    let a = ms_do(v, m, n, align);
    if a != 0 && old != 0 {
        let d = v.mem.slice(p, old.min(n)).to_vec();
        v.mem.slice_mut(a, d.len() as u32).copy_from_slice(&d);
        v.k.spaces.get_mut(&m).unwrap().free(p);
    }
    a
}
fn ms_realloc(v: &mut Vita) -> u32 {
    ms_resize(v, 16)
}
fn ms_reallocalign(v: &mut Vita) -> u32 {
    let a = v.a(3);
    ms_resize(v, a)
}
fn ms_usable(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.k.spaces.values().find_map(|h| h.used.get(&p).copied()).unwrap_or(0)
}
fn ms_empty(v: &mut Vita) -> u32 {
    v.k.spaces.get(&v.a(0)).is_none_or(|h| h.used.is_empty()) as u32
}
fn ms_stats(v: &mut Vita) -> u32 {
    let (m, p) = (v.a(0), v.a(1));
    if let Some(h) = v.k.spaces.get(&m) {
        let used: u32 = h.used.values().sum();
        for (i, w) in [h.size, h.size, used, used].into_iter().enumerate() {
            v.mem.w32(p + 4 * i as u32, w);
        }
    }
    0
}

pub const TABLE: &[(&str, F)] = &[
    ("sceKernelAllocMemBlock", alloc),
    ("sceKernelAllocMemBlockForVM", alloc_vm),
    ("sceKernelFreeMemBlock", free),
    ("sceKernelFreeMemBlockForVM", free),
    ("sceKernelGetMemBlockBase", base),
    ("sceKernelFindMemBlockByAddr", find),
    ("sceKernelGetMemBlockInfoByAddr", info),
    ("sceKernelGetMemBlockInfoByRange", info),
    ("sceKernelGetFreeMemorySize", free_size),
    ("sceKernelSyncVMDomain", sync_vm),
    ("sceKernelOpenVMDomain", zero),
    ("sceKernelCloseVMDomain", sync_vm),
    ("sceKernelGetModel", model),
    ("sceKernelGetModelForCDialog", model),
    ("sceKernelIsPSVitaTV", zero),
    ("sceKernelCheckModelCapability", zero),
    ("sceClibMspaceCreate", ms_create),
    ("sceClibMspaceDestroy", ms_destroy),
    ("sceClibMspaceMalloc", ms_malloc),
    ("sceClibMspaceCalloc", ms_calloc),
    ("sceClibMspaceMemalign", ms_memalign),
    ("sceClibMspaceFree", ms_free),
    ("sceClibMspaceRealloc", ms_realloc),
    ("sceClibMspaceReallocalign", ms_reallocalign),
    ("sceClibMspaceMallocUsableSize", ms_usable),
    ("sceClibMspaceIsHeapEmpty", ms_empty),
    ("sceClibMspaceMallocStats", ms_stats),
    ("sceClibMspaceMallocStatsFast", ms_stats),
];
