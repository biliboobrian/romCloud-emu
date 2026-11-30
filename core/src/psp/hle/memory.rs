//! Mémoire : partitions, blocs, tas du noyau.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Where {
    Low,
    High,
}

#[derive(Clone)]
struct Part {
    addr: u32,
    size: u32,
    used: bool,
    tag: String,
}

/// Réserve de mémoire : blocs contigus triés par adresse.
#[derive(Clone)]
pub struct Heap {
    pub base: u32,
    pub size: u32,
    unit: u32,
    parts: Vec<Part>,
}

pub struct Block {
    pub addr: u32,
    pub size: u32,
    pub name: String,
}

impl Heap {
    pub fn new(base: u32, size: u32) -> Heap {
        Heap::with_unit(base, size, 256)
    }
    pub fn with_unit(base: u32, size: u32, unit: u32) -> Heap {
        Heap { base, size, unit, parts: vec![Part { addr: base, size, used: false, tag: String::new() }] }
    }
    fn round(&self, size: u32) -> Option<u32> {
        size.checked_add(self.unit - 1).map(|s| s & !(self.unit - 1))
    }
    /// Prend [addr, addr + size) dans le bloc libre `i`.
    fn carve(&mut self, i: usize, addr: u32, size: u32, tag: &str) {
        let p = self.parts[i].clone();
        let mut v = Vec::with_capacity(3);
        if addr > p.addr {
            v.push(Part { addr: p.addr, size: addr - p.addr, used: false, tag: String::new() });
        }
        v.push(Part { addr, size, used: true, tag: tag.into() });
        let end = addr + size;
        if end < p.addr + p.size {
            v.push(Part { addr: end, size: p.addr + p.size - end, used: false, tag: String::new() });
        }
        self.parts.splice(i..=i, v);
    }
    pub fn alloc(&mut self, size: u32, align: u32, w: Where, tag: &str) -> Option<u32> {
        let size = self.round(size.max(1))?;
        let align = align.max(self.unit) as u64;
        let n = self.parts.len();
        let order: Vec<usize> = if w == Where::Low { (0..n).collect() } else { (0..n).rev().collect() };
        for i in order {
            let p = &self.parts[i];
            if p.used || p.size < size {
                continue;
            }
            let (lo, hi) = (p.addr as u64, p.addr as u64 + p.size as u64);
            let a = if w == Where::Low { lo.div_ceil(align) * align } else { (hi - size as u64) / align * align };
            if a >= lo && a + size as u64 <= hi {
                self.carve(i, a as u32, size, tag);
                return Some(a as u32);
            }
        }
        None
    }
    /// Premier bloc libre assez grand, pris par la fin.
    pub fn alloc_tail(&mut self, size: u32, tag: &str) -> Option<u32> {
        let size = self.round(size)?;
        let i = self.parts.iter().position(|p| !p.used && p.size >= size)?;
        let a = self.parts[i].addr + self.parts[i].size - size;
        self.carve(i, a, size, tag);
        Some(a)
    }
    /// À une adresse précise (arrondie au-dessous).
    pub fn alloc_at(&mut self, addr: u32, size: u32, tag: &str) -> bool {
        let a = addr & !(self.unit - 1);
        let Some(size) = self.round(size.saturating_add(addr - a)) else { return false };
        let Some(i) = self.parts.iter().position(|p| !p.used && p.addr <= a && a as u64 + size as u64 <= p.addr as u64 + p.size as u64) else { return false };
        self.carve(i, a, size, tag);
        true
    }
    pub fn free(&mut self, addr: u32) -> bool {
        match self.parts.iter().position(|p| p.used && addr >= p.addr && addr < p.addr + p.size) {
            Some(i) => {
                self.release(i);
                true
            }
            None => false,
        }
    }
    pub fn free_exact(&mut self, addr: u32) -> bool {
        match self.parts.iter().position(|p| p.used && p.addr == addr) {
            Some(i) => {
                self.release(i);
                true
            }
            None => false,
        }
    }
    fn release(&mut self, i: usize) {
        self.parts[i].used = false;
        self.parts[i].tag.clear();
        if i + 1 < self.parts.len() && !self.parts[i + 1].used {
            self.parts[i].size += self.parts[i + 1].size;
            self.parts.remove(i + 1);
        }
        if i > 0 && !self.parts[i - 1].used {
            self.parts[i - 1].size += self.parts[i].size;
            self.parts.remove(i);
        }
    }
    pub fn total_free(&self) -> u32 {
        self.parts.iter().filter(|p| !p.used).map(|p| p.size).sum()
    }
    pub fn max_free(&self) -> u32 {
        self.parts.iter().filter(|p| !p.used).map(|p| p.size).max().unwrap_or(0)
    }
    pub fn used_block(&self, addr: u32) -> Option<(u32, u32)> {
        self.parts.iter().find(|p| p.used && addr >= p.addr && addr < p.addr + p.size).map(|p| (p.addr, p.size))
    }
}

fn heap_of(p: &mut Psp, part: u32) -> Option<&mut Heap> {
    match part {
        2 | 6 => Some(&mut p.k.user),
        1 | 3 | 4 => Some(&mut p.k.kernel),
        _ => None,
    }
}

fn alloc_part(p: &mut Psp) {
    let (part, name, kind, size, addr) = (p.a(0), p.a(1), p.a(2), p.a(3), p.a(4));
    let Some(name) = p.mem.cstr(name).filter(|_| name != 0) else { return p.ret(err::ERROR) };
    if size == 0 {
        return p.ret(err::MEMBLOCK_ALLOC);
    }
    if !(1..=9).contains(&part) || part == 7 {
        return p.ret(err::ILLEGAL_ARGUMENT);
    }
    if part != 2 && part != 6 && part != 5 {
        return p.ret(err::ILLEGAL_PARTITION);
    }
    if part == 5 {
        return p.ret(err::ILLEGAL_PARTITION);
    }
    if kind > 4 {
        return p.ret(err::ILLEGAL_MEMBLOCKTYPE);
    }
    if kind >= 3 && (addr == 0 || !addr.is_power_of_two()) {
        return p.ret(0x8002_00E4);
    }
    let h = heap_of(p, part).unwrap();
    let a = match kind {
        0 => h.alloc(size, 256, Where::Low, &name),
        1 => h.alloc(size, 256, Where::High, &name),
        2 => h.alloc_at(addr, size, &name).then_some(addr & !0xFF),
        3 => h.alloc(size, addr, Where::Low, &name),
        _ => h.alloc(size, addr, Where::High, &name),
    };
    match a {
        Some(a) => {
            let size = (size + 255) & !255;
            let id = p.new_obj(Obj::Block(Block { addr: a, size, name }));
            p.ret(id);
        }
        None => p.ret(err::MEMBLOCK_ALLOC),
    }
}
fn free_part(p: &mut Psp) {
    let id = p.a(0);
    match p.objs.get(&id) {
        Some(Obj::Block(b)) => {
            let a = b.addr;
            if !p.k.user.free(a) {
                p.k.kernel.free(a);
            }
            p.objs.remove(&id);
            p.ret(0);
        }
        _ => p.ret(err::UNKNOWN_UID),
    }
}
fn block_addr(p: &mut Psp) {
    let id = p.a(0);
    let v = match p.objs.get(&id) {
        Some(Obj::Block(b)) => b.addr,
        _ => err::UNKNOWN_UID,
    };
    p.ret(v);
}
fn alloc_block(p: &mut Psp) {
    let (name, kind, size, opt) = (p.a(0), p.a(1), p.a(2), p.a(3));
    let Some(name) = p.mem.cstr(name).filter(|_| name != 0) else { return p.ret(err::ERROR) };
    if kind > 1 {
        return p.ret(err::ILLEGAL_MEMBLOCKTYPE);
    }
    if size == 0 {
        return p.ret(err::MEMBLOCK_ALLOC);
    }
    if opt != 0 && p.mem.r32(opt) != 4 {
        return p.ret(err::ILLEGAL_ARGUMENT);
    }
    match p.k.user.alloc(size, 256, if kind == 0 { Where::Low } else { Where::High }, &name) {
        Some(a) => {
            let id = p.new_obj(Obj::Block(Block { addr: a, size: (size + 255) & !255, name }));
            p.ret(id);
        }
        None => p.ret(err::MEMBLOCK_ALLOC),
    }
}
fn block_ptr(p: &mut Psp) {
    let (id, out) = (p.a(0), p.a(1));
    match p.objs.get(&id) {
        Some(Obj::Block(b)) => {
            p.mem.w32(out, b.addr);
            p.ret(0);
        }
        _ => p.ret(err::UNKNOWN_UID),
    }
}
fn set_sdk(p: &mut Psp) {
    p.k.sdk_version = p.a(0);
    p.ret(0);
}

/// printf du noyau vers la sortie des essais.
fn printf(p: &mut Psp) {
    let s = format(p, 0);
    p.output.extend_from_slice(s.as_bytes());
    p.ret(0);
}
/// Texte mis en forme à partir de l'argument `i` (format puis valeurs).
pub fn format(p: &Psp, i: usize) -> String {
    let f = p.mem.cstr(p.a(i)).unwrap_or_default();
    let mut out = String::new();
    let mut k = i + 1;
    let mut it = f.chars().peekable();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let (mut zero, mut width, mut left) = (false, 0usize, false);
        while let Some(&d) = it.peek() {
            match d {
                '0' if width == 0 => zero = true,
                '-' => left = true,
                '0'..='9' => width = width * 10 + d as usize - 48,
                'l' | 'h' | '.' | '#' | '+' => {}
                _ => break,
            }
            it.next();
        }
        let s = match it.next() {
            Some('d' | 'i') => {
                k += 1;
                (p.a(k - 1) as i32).to_string()
            }
            Some('u') => {
                k += 1;
                p.a(k - 1).to_string()
            }
            Some('x' | 'p') => {
                k += 1;
                format!("{:x}", p.a(k - 1))
            }
            Some('X') => {
                k += 1;
                format!("{:X}", p.a(k - 1))
            }
            Some('c') => {
                k += 1;
                ((p.a(k - 1) as u8) as char).to_string()
            }
            Some('s') => {
                k += 1;
                p.mem.cstr(p.a(k - 1)).unwrap_or_default()
            }
            Some(c) => c.to_string(),
            None => String::new(),
        };
        let pad = width.saturating_sub(s.len());
        if left {
            out.push_str(&s);
            out.push_str(&" ".repeat(pad));
        } else {
            out.push_str(&(if zero { "0" } else { " " }).repeat(pad));
            out.push_str(&s);
        }
    }
    out
}

fn create_heap(p: &mut Psp) {
    let (_part, size, flags, _name) = (p.a(0), p.a(1), p.a(2), p.a(3));
    let w = if flags & 2 != 0 { Where::High } else { Where::Low };
    match p.k.user.alloc(size, 256, w, "heap") {
        Some(a) => {
            let id = p.new_obj(Obj::Block(Block { addr: a, size, name: "heap".into() }));
            p.k.heaps.insert(id, Heap::with_unit(a + 128, size.saturating_sub(128) & !7, 8));
            p.ret(id);
        }
        None => p.ret(err::MEMBLOCK_ALLOC),
    }
}
fn heap_alloc(p: &mut Psp) {
    let (id, size) = (p.a(0), p.a(1));
    let v = p.k.heaps.get_mut(&id).and_then(|h| h.alloc(size, 8, Where::Low, "")).unwrap_or(0);
    p.ret(v);
}
fn heap_free(p: &mut Psp) {
    let (id, a) = (p.a(0), p.a(1));
    let ok = p.k.heaps.get_mut(&id).is_some_and(|h| h.free(a));
    p.ret(if ok { 0 } else { 0x8002_00E5 });
}
fn heap_delete(p: &mut Psp) {
    let id = p.a(0);
    if p.k.heaps.remove(&id).is_some() {
        if let Some(Obj::Block(b)) = p.objs.remove(&id) {
            p.k.user.free(b.addr);
        }
        p.ret(0);
    } else {
        p.ret(err::UNKNOWN_UID);
    }
}

fn icache_all(p: &mut Psp) {
    p.e.invalidate_all();
    p.ret(0);
}
fn icache_range(p: &mut Psp) {
    let (a, n) = (p.a(0), p.a(1));
    p.e.invalidate(a, n);
    p.ret(0);
}
fn ok(p: &mut Psp) {
    p.ret(0);
}
fn dcache_range(p: &mut Psp) {
    let n = p.a(1);
    p.ret(if (n as i32) < 0 { 0x8000_0104 } else { 0 });
}

pub const TABLE: &[(&str, F)] = &[
    ("sceKernelAllocPartitionMemory", alloc_part),
    ("sceKernelFreePartitionMemory", free_part),
    ("sceKernelGetBlockHeadAddr", block_addr),
    ("sceKernelMaxFreeMemSize", |p| {
        let v = p.k.user.max_free();
        p.ret(v)
    }),
    ("sceKernelTotalFreeMemSize", |p| {
        let v = p.k.user.total_free();
        p.ret(v)
    }),
    ("0xFE707FDF AllocMemoryBlock", alloc_block),
    ("0x50F61D8A FreeMemoryBlock", free_part),
    ("0xDB83A952 GetMemoryBlockPtr", block_ptr),
    ("0xEDA40FF1 SysMemUserForUser_EDA40FF1", ok),
    ("sceKernelDevkitVersion", |p| p.ret(0x0606_0010)),
    ("sceKernelGetCompiledSdkVersion", |p| {
        let v = p.k.sdk_version;
        p.ret(v)
    }),
    ("sceKernelSetCompiledSdkVersion", set_sdk),
    ("sceKernelSetCompiledSdkVersion370", set_sdk),
    ("sceKernelSetCompiledSdkVersion380_390", set_sdk),
    ("sceKernelSetCompiledSdkVersion395", set_sdk),
    ("sceKernelSetCompiledSdkVersion401_402", set_sdk),
    ("sceKernelSetCompiledSdkVersion500_505", set_sdk),
    ("sceKernelSetCompiledSdkVersion507", set_sdk),
    ("sceKernelSetCompiledSdkVersion600_602", set_sdk),
    ("sceKernelSetCompiledSdkVersion603_605", set_sdk),
    ("sceKernelSetCompiledSdkVersion606", set_sdk),
    ("0x7591C7DB sceKernelSetCompiledSdkVersion", set_sdk),
    ("0x342061E5 sceKernelSetCompiledSdkVersion370", set_sdk),
    ("0x315AD3A0 sceKernelSetCompiledSdkVersion380_390", set_sdk),
    ("0xEBD5C3E6 sceKernelSetCompiledSdkVersion395", set_sdk),
    ("0x057E7380 sceKernelSetCompiledSdkVersion401_402", set_sdk),
    ("0x91DE343C sceKernelSetCompiledSdkVersion500_505", set_sdk),
    ("0x7893F79A sceKernelSetCompiledSdkVersion507", set_sdk),
    ("0x35669D4C sceKernelSetCompiledSdkVersion600_602", set_sdk),
    ("0x1B4217BC sceKernelSetCompiledSdkVersion603_605", set_sdk),
    ("0x358CA1BB sceKernelSetCompiledSdkVersion606", set_sdk),
    ("sceKernelSetCompilerVersion", |p| {
        p.k.compiler = p.a(0);
        p.ret(0)
    }),
    ("sceKernelPrintf", printf),
    ("0x13A5ABEF sceKernelPrintf", printf),
    ("sceKernelCreateHeap", create_heap),
    ("sceKernelAllocHeapMemory", heap_alloc),
    ("sceKernelAllocHeapMemoryWithOption", heap_alloc),
    ("sceKernelFreeHeapMemory", heap_free),
    ("sceKernelDeleteHeap", heap_delete),
    ("sceKernelHeapTotalFreeSize", |p| {
        let v = p.k.heaps.get(&p.a(0)).map(|h| h.total_free()).unwrap_or(err::UNKNOWN_UID);
        p.ret(v)
    }),
    ("sceKernelDcacheWritebackAll", ok),
    ("sceKernelDcacheWritebackInvalidateAll", ok),
    ("sceKernelDcacheWritebackRange", dcache_range),
    ("sceKernelDcacheWritebackInvalidateRange", dcache_range),
    ("sceKernelDcacheInvalidateRange", dcache_range),
    ("sceKernelDcacheProbe", ok),
    ("sceKernelDcacheReadTag", ok),
    ("sceKernelDcacheInvalidateAll", ok),
    ("sceKernelIcacheInvalidateAll", icache_all),
    ("sceKernelIcacheInvalidateRange", icache_range),
    ("sceKernelIcacheClearAll", icache_all),
    ("sceKernelIcacheProbe", ok),
];
