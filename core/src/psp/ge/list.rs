//! Fonctions sceGe : files de listes, synchronisation, rappels.
use super::{Ge, Stop};
use crate::psp::hle::thread::W;
use crate::psp::hle::{err, IntrCall, IntrDone, F};
use crate::psp::{Ev, Psp};

pub const COMPLETED: u32 = 0;
pub const QUEUED: u32 = 1;
pub const DRAWING: u32 = 2;
pub const STALLING: u32 = 3;
pub const PAUSED: u32 = 4;

const BASE_ID: u32 = 0x3500_0000;

#[derive(Default, Clone)]
pub struct List {
    pub used: bool,
    pub start: u32,
    pub pc: u32,
    pub stall: u32,
    pub cb: i32,
    pub stack: Vec<(u32, u32, u32)>,
    pub state: u32,
    pub finish_arg: u32,
    pub sub: u32,
    pub end_arg: u32,
    pub signal: u32,
    pub gen: u64,
    pub ctx: u32,
    pub started: bool,
    /// Exécutée, sa fin sera signalée à cette date.
    pub done_at: u64,
    pub paused_by_signal: bool,
}

#[derive(Clone, Copy)]
pub struct GeCb {
    pub sig: u32,
    pub sig_arg: u32,
    pub fin: u32,
    pub fin_arg: u32,
    pub gp: u32,
}

/// Pixels dessinés par microseconde (durée simulée du GE).
const PIXELS_PER_US: u64 = 332;

impl Psp {
    /// Avance les listes de la file.
    pub fn ge_advance(&mut self) {
        loop {
            if self.ge.paused {
                return;
            }
            let Some(&id) = self.ge.queue.first() else { return };
            let l = &self.ge.lists[id as usize];
            if l.done_at != 0 || l.state == PAUSED {
                return;
            }
            let mut l = std::mem::take(&mut self.ge.lists[id as usize]);
            if !l.started {
                l.started = true;
                if l.ctx != 0 {
                    self.ge.save_context(l.ctx);
                }
                self.ge.offset = 0;
                self.ge.cmd[0x10] = 0x1000_0000;
                self.ge.tex.epoch += 1;
            }
            l.state = DRAWING;
            let t = std::time::Instant::now();
            self.ge.cost = 0;
            let stop = self.ge.run(&mut l);
            // Une liste en attente de la suite n'est pas encore lisible par le programme : rien à terminer.
            if stop != Stop::Stall {
                self.ge.flush();
            }
            self.ge_time += t.elapsed().as_secs_f64();
            // Pixels : 4 par cycle à 166 MHz au mieux sur la console ; 2 ici, pour les accès à la mémoire (textures,
            // mélange). À 100 par microseconde, Ridge Racer 2 tombait à 12 images par seconde en course.
            let us = 2 + self.ge.cost / 200 + self.ge.r.take_pixels() / PIXELS_PER_US;
            match stop {
                Stop::Stall => {
                    l.state = STALLING;
                    self.ge.lists[id as usize] = l;
                    return;
                }
                Stop::Signal => {
                    l.gen += 1;
                    let gen = l.gen;
                    l.done_at = self.cycles + us * self.mhz;
                    self.ge.lists[id as usize] = l;
                    self.schedule_us(us, Ev::GeSignal(id, gen));
                    return;
                }
                Stop::Finish | Stop::Bad => {
                    if stop == Stop::Bad {
                        self.warn(&format!("GE : liste hors de la mémoire ({:08x})", l.pc));
                    }
                    l.gen += 1;
                    let gen = l.gen;
                    l.done_at = self.cycles + us * self.mhz;
                    self.ge.lists[id as usize] = l;
                    self.schedule_us(us, Ev::GeDone(id, gen));
                    return;
                }
            }
        }
    }

    pub fn ge_done(&mut self, id: u32, gen: u64) {
        let l = &mut self.ge.lists[id as usize];
        if !l.used || l.gen != gen || l.done_at == 0 {
            return;
        }
        l.done_at = 0;
        l.state = COMPLETED;
        l.used = false;
        l.started = false;
        let (cb, arg, pc, ctx) = (l.cb, l.finish_arg, l.pc, l.ctx);
        self.ge.queue.retain(|&x| x != id);
        if ctx != 0 {
            self.ge.restore_context(ctx);
        }
        if let Some(Some(c)) = self.ge.callbacks.get(cb as usize).copied().filter(|_| cb >= 0) {
            if c.fin != 0 {
                let addr = pc;
                self.queue_intr(IntrCall { entry: c.fin, args: [arg, c.fin_arg, addr, 0], gp: c.gp, done: IntrDone::Ge(id, 0) });
            }
        }
        self.ge_process();
        self.ge_advance();
    }
    pub fn ge_signal_event(&mut self, id: u32, gen: u64) {
        let l = &mut self.ge.lists[id as usize];
        if !l.used || l.gen != gen || l.done_at == 0 {
            return;
        }
        l.done_at = 0;
        let (cb, arg, pc, kind) = (l.cb, l.sub, l.pc, l.signal);
        let mut called = false;
        if let Some(Some(c)) = self.ge.callbacks.get(cb as usize).copied().filter(|_| cb >= 0) {
            if c.sig != 0 {
                self.queue_intr(IntrCall { entry: c.sig, args: [arg, c.sig_arg, pc, 0], gp: c.gp, done: IntrDone::Ge(id, kind) });
                called = true;
            }
        }
        match kind {
            // Suspension : la liste reprend après le gestionnaire.
            1 if called => {
                self.ge.lists[id as usize].state = PAUSED;
                self.ge.lists[id as usize].paused_by_signal = true;
            }
            3 => {
                self.ge.lists[id as usize].state = PAUSED;
            }
            _ => {}
        }
        self.ge_advance();
    }
    pub fn ge_callback_returned(&mut self, id: u32, kind: u32) {
        let l = &mut self.ge.lists[id as usize];
        if kind == 1 && l.paused_by_signal {
            l.paused_by_signal = false;
            l.state = QUEUED;
        }
        self.ge_advance();
    }
    /// Fils qui attendent une liste ou la fin du dessin.
    pub fn ge_process(&mut self) {
        for id in 0..64 {
            if self.ge.lists[id as usize].used {
                continue;
            }
            for th in self.waiters(W::GeList, id, false) {
                self.wake(th, 0);
            }
        }
        if self.ge.queue.is_empty() {
            for th in self.waiters(W::GeDraw, 0, false) {
                self.wake(th, 0);
            }
        }
    }
}

fn enqueue(p: &mut Psp, head: bool) {
    let (list, stall, cb, opt) = (p.a(0), p.a(1), p.a(2) as i32, p.a(3));
    if list & 3 != 0 || stall & 3 != 0 || !p.mem.valid(list) {
        return p.ret(0x8000_0103);
    }
    let mut ctx = 0;
    if opt != 0 && p.mem.valid(opt) && p.mem.r32(opt) >= 8 {
        ctx = p.mem.r32(opt + 4);
    }
    let active = |l: &List| l.used;
    if p.ge.lists.iter().any(|l| active(l) && l.start & 0x0FFF_FFFF == list & 0x0FFF_FFFF && l.state != COMPLETED) && !p.ge.queue.is_empty() && p.k.sdk_version > 0x0200_0010 {
        return p.ret(0x8000_0021);
    }
    if head && !p.ge.queue.is_empty() && !p.ge.paused && p.ge.lists[p.ge.queue[0] as usize].state != PAUSED {
        return p.ret(0x8000_01FE);
    }
    let Some(id) = (0..64u32).find(|&i| !p.ge.lists[i as usize].used) else { return p.ret(0x8000_0022) };
    let gen = p.ge.lists[id as usize].gen + 1;
    p.ge.lists[id as usize] = List { used: true, start: list, pc: list & 0x0FFF_FFFF, stall: stall & 0x0FFF_FFFF, cb, state: QUEUED, gen, ctx, ..Default::default() };
    if head {
        p.ge.queue.insert(0, id);
        p.ge.paused = false;
        p.ge.lists[id as usize].state = PAUSED;
    } else {
        p.ge.queue.push(id);
    }
    p.ret(BASE_ID + id);
    p.ge_advance();
    p.eat_us(12);
}
fn id_of(p: &Psp, v: u32) -> Option<u32> {
    let i = v.wrapping_sub(BASE_ID);
    (i < 64 && (p.ge.lists[i as usize].gen > 0)).then_some(i)
}
fn dequeue(p: &mut Psp) {
    let Some(i) = id_of(p, p.a(0)) else { return p.ret(0x8000_0100) };
    let l = &mut p.ge.lists[i as usize];
    if !l.used {
        return p.ret(0x8000_0100);
    }
    if l.started && l.state != PAUSED {
        return p.ret(0x8000_0021);
    }
    l.used = false;
    l.state = COMPLETED;
    l.gen += 1;
    l.done_at = 0;
    p.ge.queue.retain(|&x| x != i);
    p.ret(0);
    p.ge_process();
    p.ge_advance();
}
fn update_stall(p: &mut Psp) {
    let (id, addr) = (p.a(0), p.a(1));
    let Some(i) = id_of(p, id) else { return p.ret(0x8000_0100) };
    if !p.ge.lists[i as usize].used {
        return p.ret(0x8000_01FE + 0);
    }
    p.ge.lists[i as usize].stall = addr & 0x0FFF_FFFF;
    p.ret(0);
    p.eat_us(1);
    p.ge_advance();
}
fn list_sync(p: &mut Psp) {
    let (id, mode) = (p.a(0), p.a(1));
    let Some(i) = id_of(p, id) else { return p.ret(0x8000_0100) };
    if mode > 1 {
        return p.ret(0x8000_0107);
    }
    let l = &p.ge.lists[i as usize];
    if mode == 1 {
        let first = p.ge.queue.first() == Some(&i);
        let v = if !l.used {
            COMPLETED
        } else if l.state == PAUSED && !l.paused_by_signal {
            PAUSED
        } else if !first || !l.started {
            QUEUED
        } else if l.state == STALLING {
            STALLING
        } else {
            DRAWING
        };
        return p.ret(v);
    }
    if !p.can_wait() {
        return;
    }
    if !p.ge.lists[i as usize].used {
        return p.ret(0);
    }
    p.wait(W::GeList, i, [0; 4], 0, false);
}
fn draw_sync(p: &mut Psp) {
    let mode = p.a(0);
    if mode > 1 {
        return p.ret(0x8000_0107);
    }
    if mode == 1 {
        let v = match p.ge.queue.first() {
            None => COMPLETED,
            Some(&i) => {
                let l = &p.ge.lists[i as usize];
                if l.state == STALLING {
                    STALLING
                } else {
                    DRAWING
                }
            }
        };
        return p.ret(v);
    }
    if !p.can_wait() {
        return;
    }
    if p.ge.queue.is_empty() {
        return p.ret(0);
    }
    p.wait(W::GeDraw, 0, [0; 4], 0, false);
}
fn set_callback(p: &mut Psp) {
    let a = p.a(0);
    let Some(i) = p.ge.callbacks.iter().position(|c| c.is_none()) else { return p.ret(0x8000_0022) };
    let gp = p.gp();
    let c = GeCb { sig: p.mem.r32(a), sig_arg: p.mem.r32(a + 4), fin: p.mem.r32(a + 8), fin_arg: p.mem.r32(a + 12), gp };
    p.ge.callbacks[i] = Some(c);
    p.ret(i as u32);
}
fn unset_callback(p: &mut Psp) {
    let i = p.a(0) as usize;
    if i >= 16 {
        return p.ret(0x8000_0100);
    }
    let old = p.ge.callbacks[i].take();
    p.ret(if old.is_some() { 0 } else { 0x8000_0100 });
}
fn ge_break(p: &mut Psp) {
    let mode = p.a(0);
    if mode > 1 {
        return p.ret(0x8000_0107);
    }
    let Some(&i) = p.ge.queue.first() else { return p.ret(0x8000_0020) };
    if mode == 1 {
        for q in p.ge.queue.clone() {
            let l = &mut p.ge.lists[q as usize];
            l.used = false;
            l.gen += 1;
            l.done_at = 0;
            l.state = COMPLETED;
        }
        p.ge.queue.clear();
        p.ret(0);
        p.ge_process();
        return;
    }
    p.ge.lists[i as usize].state = PAUSED;
    p.ge.lists[i as usize].paused_by_signal = false;
    p.ret(BASE_ID + i);
}
fn ge_continue(p: &mut Psp) {
    let Some(&i) = p.ge.queue.first() else { return p.ret(0) };
    if p.ge.lists[i as usize].state != PAUSED {
        return p.ret(0x8000_0020);
    }
    p.ge.lists[i as usize].state = QUEUED;
    p.ret(0);
    p.ge_advance();
}

impl Ge {
    /// Contexte : registres et matrices (2048 octets).
    pub fn save_context(&mut self, a: u32) {
        self.flush();
        for i in 0..256 {
            self.mem.w32(a + 4 * i, self.cmd[i as usize]);
        }
        let mut o = 1024;
        for m in self.raw_m.iter() {
            for v in m {
                self.mem.w32(a + o, *v);
                o += 4;
            }
        }
        self.mem.w32(a + 2000, self.vaddr);
        self.mem.w32(a + 2004, self.iaddr);
        self.mem.w32(a + 2008, self.offset);
    }
    pub fn restore_context(&mut self, a: u32) {
        self.flush();
        for i in 0..256 {
            self.cmd[i as usize] = self.mem.r32(a + 4 * i);
        }
        let mut o = 1024;
        for k in 0..5 {
            for i in 0..self.raw_m[k].len() {
                let v = self.mem.r32(a + o);
                self.raw_m[k][i] = v;
                let f = super::f24(v);
                match k {
                    0 => self.bones[i] = f,
                    1 => self.world[i] = f,
                    2 => self.view[i] = f,
                    3 => self.proj[i] = f,
                    _ => self.texm[i] = f,
                }
                o += 4;
            }
        }
        self.vaddr = self.mem.r32(a + 2000);
        self.iaddr = self.mem.r32(a + 2004);
        self.offset = self.mem.r32(a + 2008);
        let d = self.c(0xC4);
        self.state = None;
        let _ = d;
    }
}

fn get_mtx(p: &mut Psp) {
    let (k, a) = (p.a(0), p.a(1));
    if k >= 12 {
        return p.ret(0x8000_0107 - 5 + 0x0);
    }
    let (m, off, n) = match k {
        0..=7 => (0, k as usize * 12, 12),
        8 => (1, 0, 12),
        9 => (2, 0, 12),
        10 => (3, 0, 16),
        _ => (4, 0, 12),
    };
    for i in 0..n {
        let v = p.ge.raw_m[m][off + i] << 8 >> 8;
        p.mem.w32(a + 4 * i as u32, v);
    }
    p.ret(0);
}
fn get_cmd(p: &mut Psp) {
    let i = p.a(0);
    if i >= 256 {
        return p.ret(0x8000_0102);
    }
    let v = p.ge.cmd[i as usize];
    p.ret(v);
}
fn get_stack(p: &mut Psp) {
    let (i, a) = (p.a(0) as i32, p.a(1));
    let Some(&q) = p.ge.queue.first() else { return p.ret(0) };
    let s = p.ge.lists[q as usize].stack.clone();
    if i >= s.len() as i32 {
        return p.ret(0x8000_0102);
    }
    if i >= 0 && a != 0 {
        let e = s[s.len() - 1 - i as usize];
        for (k, v) in [0, e.0, e.1, 0, 0, e.2, 0, 0].iter().enumerate() {
            p.mem.w32(a + 4 * k as u32, *v);
        }
    }
    p.ret(s.len() as u32);
}

pub const TABLE: &[(&str, F)] = &[
    ("sceGeEdramGetAddr", |p| p.ret(0x0400_0000)),
    ("sceGeEdramGetSize", |p| p.ret(0x20_0000)),
    ("sceGeEdramSetSize", |p| p.ret(0)),
    ("sceGeEdramSetAddrTranslation", |p| {
        let v = p.a(0);
        if v != 0 && (!(0x200..=0x1000).contains(&v) || !v.is_power_of_two()) {
            return p.ret(0x8000_01FE);
        }
        let old = p.ge.edram_translation;
        p.ge.edram_translation = v;
        p.ret(old)
    }),
    ("sceGeListEnQueue", |p| enqueue(p, false)),
    ("sceGeListEnQueueHead", |p| enqueue(p, true)),
    ("sceGeListDeQueue", dequeue),
    ("sceGeListUpdateStallAddr", update_stall),
    ("sceGeListSync", list_sync),
    ("sceGeDrawSync", draw_sync),
    ("sceGeSetCallback", set_callback),
    ("sceGeUnsetCallback", unset_callback),
    ("sceGeBreak", ge_break),
    ("sceGeContinue", ge_continue),
    ("sceGeSaveContext", |p| {
        let a = p.a(0);
        if !p.ge.queue.is_empty() {
            return p.ret(u32::MAX);
        }
        p.ge.save_context(a);
        p.ret(0)
    }),
    ("sceGeRestoreContext", |p| {
        let a = p.a(0);
        if !p.ge.queue.is_empty() {
            return p.ret(0x8000_0021);
        }
        p.ge.restore_context(a);
        p.ret(0)
    }),
    ("sceGeGetMtx", get_mtx),
    ("sceGeGetCmd", get_cmd),
    ("sceGeGetStack", get_stack),
];

#[allow(dead_code)]
const _E: u32 = err::ERROR;
