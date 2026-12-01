//! Tas de coreinit (étendu, cadre, unités) et listes, tenus en mémoire du programme comme sur la console.
use super::mem::*;
use super::os::*;

const MODULES: u32 = 48 << 20;

#[derive(Default)]
pub struct Heaps {
    /// Tas de base : MEM1, MEM2, premier plan.
    pub base: [u32; 3],
    /// Tous les tas créés (MEMFindContainHeap).
    pub all: Vec<u32>,
    fill: [u32; 3],
}

const TAG_EXP: u32 = 0x4558_5048;
const TAG_FRM: u32 = 0x4652_4D48;
const TAG_UNT: u32 = 0x554E_5448;
const TAG_USR: u32 = 0x5553_5248;
const H_START: u32 = 0x18;
const H_END: u32 = 0x1C;
const H_FLAGS: u32 = 0x30;
/// Tas étendu : tête et fin des listes libre et utilisée.
const E_FREE: u32 = 0x40;
const E_USED: u32 = 0x48;
const E_GROUP: u32 = 0x50;
const E_MODE: u32 = 0x52;
const EXP: u32 = 0x54;
/// En-tête d'un bloc : attributs (décalage d'alignement bits 8-30, sens 31, groupe 0-7), taille, précédent, suivant, marque.
const BH: u32 = 0x14;

fn up(a: u32, n: u32) -> u32 {
    (a.wrapping_add(n - 1)) & !(n - 1)
}

fn header(os: &mut Os, h: u32, tag: u32, start: u32, end: u32, flags: u32) {
    os.mem.fill(h, 0, 0x54.min(start - h).max(0x40));
    os.mem.w32(h, tag);
    os.mem.w32(h + H_START, start);
    os.mem.w32(h + H_END, end);
    os.mem.w32(h + H_FLAGS, flags);
    os.mem.w16(h + 0x16, 4);
    os.heap.all.retain(|&x| x != h);
    os.heap.all.push(h);
}

// --- Tas étendu ---

fn block(os: &Os, b: u32, size: u32, attr: u32, tag: u16) {
    os.mem.w32(b, attr);
    os.mem.w32(b + 4, size);
    os.mem.w32(b + 8, 0);
    os.mem.w32(b + 12, 0);
    os.mem.w16(b + 16, tag);
}
/// Insère `b` après `prev` (0 : en tête).
fn link(os: &Os, list: u32, prev: u32, b: u32) {
    let next = if prev == 0 { os.mem.r32(list) } else { os.mem.r32(prev + 12) };
    os.mem.w32(b + 8, prev);
    os.mem.w32(b + 12, next);
    os.mem.w32(if prev == 0 { list } else { prev + 12 }, b);
    os.mem.w32(if next == 0 { list + 4 } else { next + 8 }, b);
}
fn unlink(os: &Os, list: u32, b: u32) -> u32 {
    let (p, n) = (os.mem.r32(b + 8), os.mem.r32(b + 12));
    os.mem.w32(if p == 0 { list } else { p + 12 }, n);
    os.mem.w32(if n == 0 { list + 4 } else { n + 8 }, p);
    p
}
pub fn exp_create(os: &mut Os, mem: u32, size: u32, flags: u32) -> u32 {
    let h = up(mem, 4);
    let end = mem.wrapping_add(size) & !3;
    if end < h || end - h < EXP + BH + 4 {
        return 0;
    }
    header(os, h, TAG_EXP, h + EXP, end, flags);
    let b = h + EXP;
    block(os, b, end - b - BH, 0, 0x4652);
    link(os, h + E_FREE, 0, b);
    h
}
pub fn exp_alloc(os: &mut Os, h: u32, size: u32, align: i32) -> u32 {
    if h == 0 || os.mem.r32(h) != TAG_EXP {
        return 0;
    }
    let size = up(size.max(1), 4);
    let al = align.unsigned_abs().max(4).next_power_of_two();
    let nearest = os.mem.r16(h + E_MODE) & 1 != 0;
    let mut b = os.mem.r32(h + E_FREE);
    let (mut best, mut bs) = (0, u32::MAX);
    while b != 0 {
        let n = os.mem.r32(b + 4);
        let d = up(b + BH, al);
        if n >= size && d - (b + BH) <= n - size && n < bs {
            best = b;
            bs = n;
            if !nearest {
                break;
            }
        }
        b = os.mem.r32(b + 12);
    }
    if best == 0 {
        return 0;
    }
    let (lo, hi) = (best, best + BH + bs);
    let data = if align < 0 { (hi - size) & !(al - 1) } else { up(lo + BH, al) };
    let prev = unlink(os, h + E_FREE, best);
    let hdr = data - BH;
    let mut gap = hdr - lo;
    let mut prev = prev;
    if gap >= BH + 4 {
        block(os, lo, gap - BH, 0, 0x4652);
        link(os, h + E_FREE, prev, lo);
        prev = lo;
        gap = 0;
    }
    let mut n = size;
    let rest = hi - (data + size);
    if rest >= BH + 4 {
        block(os, data + size, rest - BH, 0, 0x4652);
        link(os, h + E_FREE, prev, data + size);
    } else {
        n += rest;
    }
    let group = os.mem.r16(h + E_GROUP) as u32 & 0xFF;
    block(os, hdr, n, (align < 0) as u32 * 0x8000_0000 | gap << 8 | group, 0x5544);
    let tail = os.mem.r32(h + E_USED + 4);
    link(os, h + E_USED, tail, hdr);
    if os.mem.r32(h + H_FLAGS) & 1 != 0 {
        os.mem.fill(data, 0, n);
    }
    data
}
fn release(os: &Os, h: u32, lo: u32, hi: u32) {
    let (mut lo, mut hi) = (lo, hi);
    let mut prev = 0;
    let mut b = os.mem.r32(h + E_FREE);
    while b != 0 && b < lo {
        prev = b;
        b = os.mem.r32(b + 12);
    }
    if b != 0 && b == hi {
        hi = b + BH + os.mem.r32(b + 4);
        unlink(os, h + E_FREE, b);
    }
    if prev != 0 && prev + BH + os.mem.r32(prev + 4) == lo {
        lo = prev;
        prev = unlink(os, h + E_FREE, prev);
    }
    block(os, lo, hi - lo - BH, 0, 0x4652);
    link(os, h + E_FREE, prev, lo);
}
pub fn exp_free(os: &mut Os, h: u32, p: u32) {
    if h == 0 || p < BH || os.mem.r32(h) != TAG_EXP {
        return;
    }
    let b = p - BH;
    if os.mem.r16(b + 16) != 0x5544 {
        let s = format!("libération d'un bloc inconnu {p:08x} (lr {:08x})", os.c().s.lr);
        return os.warn(&s);
    }
    unlink(os, h + E_USED, b);
    let gap = os.mem.r32(b) >> 8 & 0x7F_FFFF;
    let hi = p + os.mem.r32(b + 4);
    os.mem.w16(b + 16, 0);
    release(os, h, b - gap, hi);
}
fn exp_resize(os: &mut Os, h: u32, p: u32, n: u32) -> u32 {
    let b = p - BH;
    let old = os.mem.r32(b + 4);
    let n = up(n, 4);
    let end = p + old;
    if n > old {
        // Le bloc libre qui suit doit suffire.
        let mut f = os.mem.r32(h + E_FREE);
        while f != 0 && f != end {
            f = os.mem.r32(f + 12);
        }
        if f == 0 || old + BH + os.mem.r32(f + 4) < n {
            return 0;
        }
        let hi = f + BH + os.mem.r32(f + 4);
        let prev = unlink(os, h + E_FREE, f);
        let rest = hi - (p + n);
        if rest >= BH + 4 {
            block(os, p + n, rest - BH, 0, 0x4652);
            link(os, h + E_FREE, prev, p + n);
            os.mem.w32(b + 4, n);
        } else {
            os.mem.w32(b + 4, hi - p);
        }
    } else if old - n >= BH + 4 {
        os.mem.w32(b + 4, n);
        release(os, h, p + n, end);
    }
    os.mem.r32(b + 4)
}
fn exp_sizes(os: &Os, h: u32, al: i32) -> (u32, u32) {
    let al = al.unsigned_abs().max(4).next_power_of_two();
    let (mut total, mut max) = (0, 0);
    let mut b = os.mem.r32(h + E_FREE);
    while b != 0 {
        let n = os.mem.r32(b + 4);
        total += n;
        max = max.max(n.saturating_sub(up(b + BH, al) - (b + BH)));
        b = os.mem.r32(b + 12);
    }
    (total, max)
}

// --- Tas en cadre ---

pub fn frm_create(os: &mut Os, mem: u32, size: u32, flags: u32) -> u32 {
    let h = up(mem, 4);
    let end = mem.wrapping_add(size) & !3;
    if end < h || end - h < 0x4C {
        return 0;
    }
    header(os, h, TAG_FRM, h + 0x4C, end, flags);
    os.mem.w32(h + 0x40, h + 0x4C);
    os.mem.w32(h + 0x44, end);
    os.mem.w32(h + 0x48, 0);
    h
}
pub fn frm_alloc(os: &mut Os, h: u32, size: u32, align: i32) -> u32 {
    if h == 0 || os.mem.r32(h) != TAG_FRM {
        return 0;
    }
    let (lo, hi) = (os.mem.r32(h + 0x40), os.mem.r32(h + 0x44));
    let size = up(size.max(1), 4);
    let al = align.unsigned_abs().max(4).next_power_of_two();
    let a = if align >= 0 {
        let a = up(lo, al);
        if a as u64 + size as u64 > hi as u64 {
            return 0;
        }
        os.mem.w32(h + 0x40, a + size);
        a
    } else {
        if hi - lo < size {
            return 0;
        }
        let a = (hi - size) & !(al - 1);
        if a < lo {
            return 0;
        }
        os.mem.w32(h + 0x44, a);
        a
    };
    if os.mem.r32(h + H_FLAGS) & 1 != 0 {
        os.mem.fill(a, 0, size);
    }
    a
}
fn frm_free(os: &Os, h: u32, mode: u32) {
    if mode & 1 != 0 {
        os.mem.w32(h + 0x40, os.mem.r32(h + H_START));
        os.mem.w32(h + 0x48, 0);
    }
    if mode & 2 != 0 {
        os.mem.w32(h + 0x44, os.mem.r32(h + H_END));
    }
}

// --- Tas de base ---

/// Crée les tas de base une fois les modules chargés.
pub fn init(os: &mut Os) {
    // Place gardée pour les modules chargés en cours de route.
    let a = ((os.ld.data_next + 0xFFFF) & !0xFFFF) + MODULES;
    os.heap.base[0] = frm_create(os, MEM1, MEM1_LEN, 4);
    os.heap.base[2] = frm_create(os, FG, 0x0280_0000, 4);
    os.heap.base[1] = exp_create(os, a, MEM2 + MEM2_LEN - a, 4);
}
pub fn default_alloc(os: &mut Os, n: u32, al: u32) -> u32 {
    let h = os.heap.base[1];
    exp_alloc(os, h, n, al as i32)
}
pub fn default_free(os: &mut Os, p: u32) {
    let h = os.heap.base[1];
    if p != 0 {
        exp_free(os, h, p)
    }
}
/// Alloue par le pointeur MEMAllocFromDefaultHeapEx, que le programme a pu remplacer, puis `then(adresse)`.
pub fn alloc_via(os: &mut Os, n: u32, al: u32, then: impl FnOnce(&mut Os, u32) + Send + 'static) {
    match replaced(os, "MEMAllocFromDefaultHeapEx") {
        Some(f) => os.call(f, &[n, al], Box::new(then)),
        None => {
            let p = default_alloc(os, n, al);
            then(os, p)
        }
    }
}
pub fn free_via(os: &mut Os, p: u32) {
    match replaced(os, "MEMFreeToDefaultHeap") {
        Some(f) => {
            let r = os.c().s.r[3];
            os.call(f, &[p], Box::new(move |os, _| os.ret(r)))
        }
        None => default_free(os, p),
    }
}
fn replaced(os: &mut Os, name: &str) -> Option<u32> {
    let v = os.ld.var("coreinit", name)?;
    let f = os.mem.r32(v);
    let own = os.stub("coreinit", &format!("_{name}"));
    (f != 0 && f != own).then_some(f)
}
fn arena(k: u32) -> usize {
    match k {
        0 => 0,
        8 => 2,
        _ => 1,
    }
}

// --- Listes ---

fn list_off(os: &Os, l: u32) -> u32 {
    os.mem.r16(l + 10) as u32
}
fn list_insert(os: &Os, l: u32, before: u32, o: u32) {
    let k = list_off(os, l);
    let prev = if before == 0 { os.mem.r32(l + 4) } else { os.mem.r32(before + k) };
    os.mem.w32(o + k, prev);
    os.mem.w32(o + k + 4, before);
    os.mem.w32(if prev == 0 { l } else { prev + k + 4 }, o);
    os.mem.w32(if before == 0 { l + 4 } else { before + k }, o);
    os.mem.w16(l + 8, os.mem.r16(l + 8).wrapping_add(1));
}

const NOP: Hle = |_| {};

pub const TABLE: &[(&str, &str, Hle)] = &[
    ("coreinit", "MEMCreateExpHeapEx", |os| {
        let (m, n, f) = (os.a(0), os.a(1), os.a(2));
        let h = exp_create(os, m, n, f & 0xFFFF);
        os.ret(h)
    }),
    ("coreinit", "MEMDestroyExpHeap", |os| {
        let h = os.a(0);
        os.heap.all.retain(|&x| x != h);
        os.ret(h)
    }),
    ("coreinit", "MEMAllocFromExpHeapEx", |os| {
        let (h, n, a) = (os.a(0), os.a(1), os.a(2) as i32);
        let p = exp_alloc(os, h, n, a);
        os.ret(p)
    }),
    ("coreinit", "MEMFreeToExpHeap", |os| {
        let (h, p) = (os.a(0), os.a(1));
        if p != 0 {
            exp_free(os, h, p)
        }
    }),
    ("coreinit", "MEMSetAllocModeForExpHeap", |os| {
        let (h, m) = (os.a(0), os.a(1));
        let o = os.mem.r16(h + E_MODE);
        os.mem.w16(h + E_MODE, o & !1 | m as u16 & 1);
        os.ret(o as u32 & 1)
    }),
    ("coreinit", "MEMGetAllocModeForExpHeap", |os| {
        let v = os.mem.r16(os.a(0) + E_MODE) as u32 & 1;
        os.ret(v)
    }),
    ("coreinit", "MEMAdjustExpHeap", |os| {
        let h = os.a(0);
        // Le dernier bloc libre, s'il touche la fin, est rendu.
        let (last, end) = (os.mem.r32(h + E_FREE + 4), os.mem.r32(h + H_END));
        if last != 0 && last + BH + os.mem.r32(last + 4) == end {
            unlink(os, h + E_FREE, last);
            os.mem.w32(h + H_END, last);
        }
        let v = os.mem.r32(h + H_END) - h;
        os.ret(v)
    }),
    ("coreinit", "MEMResizeForMBlockExpHeap", |os| {
        let (h, p, n) = (os.a(0), os.a(1), os.a(2));
        let r = exp_resize(os, h, p, n);
        os.ret(r)
    }),
    ("coreinit", "MEMGetTotalFreeSizeForExpHeap", |os| {
        let v = exp_sizes(os, os.a(0), 4).0;
        os.ret(v)
    }),
    ("coreinit", "MEMGetAllocatableSizeForExpHeapEx", |os| {
        let v = exp_sizes(os, os.a(0), os.a(1) as i32).1;
        os.ret(v)
    }),
    ("coreinit", "MEMSetGroupIDForExpHeap", |os| {
        let (h, g) = (os.a(0), os.a(1));
        let o = os.mem.r16(h + E_GROUP);
        os.mem.w16(h + E_GROUP, g as u16);
        os.ret(o as u32)
    }),
    ("coreinit", "MEMGetGroupIDForExpHeap", |os| {
        let v = os.mem.r16(os.a(0) + E_GROUP) as u32;
        os.ret(v)
    }),
    ("coreinit", "MEMGetSizeForMBlockExpHeap", |os| {
        let v = os.mem.r32(os.a(0) - BH + 4);
        os.ret(v)
    }),
    ("coreinit", "MEMGetGroupIDForMBlockExpHeap", |os| {
        let v = os.mem.r32(os.a(0) - BH) & 0xFF;
        os.ret(v)
    }),
    ("coreinit", "MEMGetAllocDirForMBlockExpHeap", |os| {
        let v = os.mem.r32(os.a(0) - BH) >> 31;
        os.ret(v)
    }),
    ("coreinit", "MEMVisitAllocatedForExpHeap", NOP),
    ("coreinit", "MEMCheckExpHeap", |os| os.ret(1)),
    ("coreinit", "MEMCheckForMBlockExpHeap", |os| os.ret(1)),
    ("coreinit", "MEMCheckHeap", |os| os.ret(1)),
    ("coreinit", "MEMCreateFrmHeapEx", |os| {
        let (m, n, f) = (os.a(0), os.a(1), os.a(2));
        let h = frm_create(os, m, n, f & 0xFFFF);
        os.ret(h)
    }),
    ("coreinit", "MEMDestroyFrmHeap", |os| {
        let h = os.a(0);
        os.heap.all.retain(|&x| x != h);
        os.ret(h)
    }),
    ("coreinit", "MEMAllocFromFrmHeapEx", |os| {
        let (h, n, a) = (os.a(0), os.a(1), os.a(2) as i32);
        let p = frm_alloc(os, h, n, a);
        os.ret(p)
    }),
    ("coreinit", "MEMFreeToFrmHeap", |os| {
        let (h, m) = (os.a(0), os.a(1));
        frm_free(os, h, m)
    }),
    ("coreinit", "MEMGetAllocatableSizeForFrmHeapEx", |os| {
        let (h, a) = (os.a(0), (os.a(1) as i32).unsigned_abs().max(4));
        let (lo, hi) = (up(os.mem.r32(h + 0x40), a), os.mem.r32(h + 0x44));
        os.ret(hi.saturating_sub(lo))
    }),
    ("coreinit", "MEMRecordStateForFrmHeap", |os| {
        let (h, tag) = (os.a(0), os.a(1));
        let (lo, hi, prev) = (os.mem.r32(h + 0x40), os.mem.r32(h + 0x44), os.mem.r32(h + 0x48));
        let p = frm_alloc(os, h, 16, 4);
        if p != 0 {
            for (i, v) in [tag, lo, hi, prev].into_iter().enumerate() {
                os.mem.w32(p + 4 * i as u32, v);
            }
            os.mem.w32(h + 0x48, p);
        }
        os.ret((p != 0) as u32)
    }),
    ("coreinit", "MEMFreeByStateToFrmHeap", |os| {
        let (h, tag) = (os.a(0), os.a(1));
        let mut s = os.mem.r32(h + 0x48);
        while tag != 0 && s != 0 && os.mem.r32(s) != tag {
            s = os.mem.r32(s + 12);
        }
        if s == 0 {
            return os.ret(0);
        }
        for (d, o) in [(0x40, 4), (0x44, 8), (0x48, 12)] {
            os.mem.w32(h + d, os.mem.r32(s + o));
        }
        os.ret(1)
    }),
    ("coreinit", "MEMAdjustFrmHeap", |os| {
        let h = os.a(0);
        let lo = os.mem.r32(h + 0x40);
        if os.mem.r32(h + 0x44) == os.mem.r32(h + H_END) {
            os.mem.w32(h + 0x44, lo);
            os.mem.w32(h + H_END, lo);
        }
        let v = os.mem.r32(h + H_END) - h;
        os.ret(v)
    }),
    ("coreinit", "MEMResizeForMBlockFrmHeap", |os| {
        let (h, p, n) = (os.a(0), os.a(1), os.a(2));
        let e = p + up(n, 4);
        if e > os.mem.r32(h + 0x44) {
            return os.ret(0);
        }
        os.mem.w32(h + 0x40, e);
        os.ret(e - p)
    }),
    ("coreinit", "MEMCreateUnitHeapEx", |os| {
        let (m, n, size, al, f) = (os.a(0), os.a(1), up(os.a(2).max(4), 4), os.a(3).max(4), os.a(4));
        let h = up(m, 4);
        let a = up(h + 0x48, al);
        let end = (m + n) & !3;
        let size = up(size, al);
        if a + size > end {
            return os.ret(0);
        }
        let k = (end - a) / size;
        header(os, h, TAG_UNT, a, a + k * size, f & 0xFFFF);
        os.mem.w32(h + 0x40, a);
        os.mem.w32(h + 0x44, size);
        for i in 0..k {
            os.mem.w32(a + i * size, if i + 1 < k { a + (i + 1) * size } else { 0 });
        }
        os.ret(h)
    }),
    ("coreinit", "MEMDestroyUnitHeap", |os| {
        let h = os.a(0);
        os.heap.all.retain(|&x| x != h);
        os.ret(h)
    }),
    ("coreinit", "MEMAllocFromUnitHeap", |os| {
        let h = os.a(0);
        let p = os.mem.r32(h + 0x40);
        if p != 0 {
            os.mem.w32(h + 0x40, os.mem.r32(p));
        }
        os.ret(p)
    }),
    ("coreinit", "MEMFreeToUnitHeap", |os| {
        let (h, p) = (os.a(0), os.a(1));
        if p != 0 {
            os.mem.w32(p, os.mem.r32(h + 0x40));
            os.mem.w32(h + 0x40, p);
        }
    }),
    ("coreinit", "MEMCountFreeBlockForUnitHeap", |os| {
        let (mut p, mut n) = (os.mem.r32(os.a(0) + 0x40), 0);
        while p != 0 && n < 1 << 24 {
            p = os.mem.r32(p);
            n += 1;
        }
        os.ret(n)
    }),
    ("coreinit", "MEMCalcHeapSizeForUnitHeap", |os| {
        let (n, k, al) = (os.a(0), os.a(1), os.a(2).max(4));
        os.ret(0x48 + (al - 4) + k * up(up(n, 4), al))
    }),
    ("coreinit", "MEMCreateUserHeapHandle", |os| {
        let (h, n) = (os.a(0), os.a(1));
        header(os, h, TAG_USR, h + 0x40, h + n, 0);
        os.ret(h)
    }),
    ("coreinit", "MEMGetBaseHeapHandle", |os| {
        let v = os.heap.base[arena(os.a(0))];
        os.ret(v)
    }),
    ("coreinit", "MEMSetBaseHeapHandle", |os| {
        let (k, h) = (arena(os.a(0)), os.a(1));
        let o = os.heap.base[k];
        os.heap.base[k] = h;
        os.ret(o)
    }),
    ("coreinit", "MEMGetArena", |os| {
        let h = os.a(0);
        let v = match os.heap.base.iter().position(|&b| b == h) {
            Some(0) => 0,
            Some(2) => 8,
            Some(_) => 1,
            None => u32::MAX,
        };
        os.ret(v)
    }),
    ("coreinit", "MEMFindContainHeap", |os| {
        let p = os.a(0);
        // Le plus petit tas qui contient le bloc.
        let v = os.heap.all.iter().copied().filter(|&h| p >= os.mem.r32(h + H_START) && p < os.mem.r32(h + H_END)).min_by_key(|&h| os.mem.r32(h + H_END) - h).unwrap_or(0);
        os.ret(v)
    }),
    ("coreinit", "MEMFindParentHeap", |os| {
        let p = os.a(0);
        let v = os.heap.all.iter().copied().filter(|&h| h != p && p >= os.mem.r32(h + H_START) && p < os.mem.r32(h + H_END)).min_by_key(|&h| os.mem.r32(h + H_END) - h).unwrap_or(0);
        os.ret(v)
    }),
    ("coreinit", "MEMDumpHeap", NOP),
    ("coreinit", "MEMGetFillValForHeap", |os| {
        let v = os.heap.fill[(os.a(0) % 3) as usize];
        os.ret(v)
    }),
    ("coreinit", "MEMSetFillValForHeap", |os| {
        let (k, v) = (os.a(0), os.a(1));
        os.heap.fill[(k % 3) as usize] = v
    }),
    ("coreinit", "_MEMAllocFromDefaultHeap", |os| {
        let n = os.a(0);
        let p = default_alloc(os, n, 0x40);
        os.ret(p)
    }),
    ("coreinit", "_MEMAllocFromDefaultHeapEx", |os| {
        let (n, a) = (os.a(0), os.a(1));
        let h = os.heap.base[1];
        let p = exp_alloc(os, h, n, a as i32);
        os.ret(p)
    }),
    ("coreinit", "_MEMFreeToDefaultHeap", |os| {
        let p = os.a(0);
        default_free(os, p)
    }),
    // Listes
    ("coreinit", "MEMInitList", |os| {
        let (l, k) = (os.a(0), os.a(1));
        os.mem.w64(l, 0);
        os.mem.w16(l + 8, 0);
        os.mem.w16(l + 10, k as u16)
    }),
    ("coreinit", "MEMAppendListObject", |os| list_insert(os, os.a(0), 0, os.a(1))),
    ("coreinit", "MEMPrependListObject", |os| list_insert(os, os.a(0), os.mem.r32(os.a(0)), os.a(1))),
    ("coreinit", "MEMInsertListObject", |os| list_insert(os, os.a(0), os.a(1), os.a(2))),
    ("coreinit", "MEMRemoveListObject", |os| {
        let (l, o) = (os.a(0), os.a(1));
        let k = list_off(os, l);
        let (p, n) = (os.mem.r32(o + k), os.mem.r32(o + k + 4));
        os.mem.w32(if p == 0 { l } else { p + k + 4 }, n);
        os.mem.w32(if n == 0 { l + 4 } else { n + k }, p);
        os.mem.w64(o + k, 0);
        os.mem.w16(l + 8, os.mem.r16(l + 8).wrapping_sub(1))
    }),
    ("coreinit", "MEMGetNextListObject", |os| {
        let (l, o) = (os.a(0), os.a(1));
        let v = if o == 0 { os.mem.r32(l) } else { os.mem.r32(o + list_off(os, l) + 4) };
        os.ret(v)
    }),
    ("coreinit", "MEMGetPrevListObject", |os| {
        let (l, o) = (os.a(0), os.a(1));
        let v = if o == 0 { os.mem.r32(l + 4) } else { os.mem.r32(o + list_off(os, l)) };
        os.ret(v)
    }),
    ("coreinit", "MEMGetNthListObject", |os| {
        let (l, n) = (os.a(0), os.a(1) & 0xFFFF);
        let k = list_off(os, l);
        let mut o = os.mem.r32(l);
        for _ in 0..n {
            if o == 0 {
                break;
            }
            o = os.mem.r32(o + k + 4);
        }
        os.ret(o)
    }),
];
