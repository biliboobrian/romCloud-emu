//! Objets de synchronisation : sémaphores, drapeaux, mutex, boîtes et tubes de messages, réserves de
//! mémoire, alarmes, minuteurs, rappels.
use super::thread::{after_cb, put_struct, Rec, Wait, W};
use super::*;
use std::collections::VecDeque;

pub struct Sema {
    pub name: String,
    pub attr: u32,
    pub init: i32,
    pub cur: i32,
    pub max: i32,
}
pub struct Evf {
    pub name: String,
    pub attr: u32,
    pub init: u32,
    pub cur: u32,
}
pub struct Mutex {
    pub name: String,
    pub attr: u32,
    pub init: i32,
    pub level: i32,
    pub owner: u32,
}
pub struct LwMutex {
    pub name: String,
    pub attr: u32,
    pub init: i32,
    pub work: u32,
}
pub struct Mbx {
    pub name: String,
    pub attr: u32,
    pub list: VecDeque<u32>,
}
pub struct Pipe {
    pub name: String,
    pub attr: u32,
    pub size: u32,
    pub buf: VecDeque<u8>,
    pub mem: u32,
}
pub struct Fpl {
    pub name: String,
    pub attr: u32,
    pub bsize: u32,
    pub n: u32,
    pub addr: u32,
    pub step: u32,
    pub used: Vec<bool>,
    pub next: usize,
}
pub struct Vpl {
    pub name: String,
    pub attr: u32,
    pub size: u32,
    pub addr: u32,
    pub heap: Heap,
}
pub struct Tls {
    pub name: String,
    pub attr: u32,
    pub index: u32,
    pub bsize: u32,
    pub n: u32,
    pub addr: u32,
    pub step: u32,
    pub used: Vec<u32>,
    pub next: usize,
}
pub struct Alarm {
    pub at: u64,
    pub func: u32,
    pub arg: u32,
    pub gp: u32,
    pub gen: u64,
}
pub struct VTimer {
    pub name: String,
    pub active: bool,
    pub base: u64,
    pub cur: u64,
    pub sched: u64,
    pub func: u32,
    pub arg: u32,
    pub gp: u32,
    pub gen: u64,
}
pub struct Callback {
    pub name: String,
    pub thread: u32,
    pub func: u32,
    pub common: u32,
    pub count: u32,
    pub arg: u32,
    pub gp: u32,
}
pub struct EventHandler {
    pub name: String,
    pub thread: u32,
    pub mask: u32,
    pub func: u32,
    pub common: u32,
}

macro_rules! obj {
    ($get:ident, $get_mut:ident, $v:ident, $t:ty) => {
        impl Psp {
            pub fn $get(&self, id: u32) -> Option<&$t> {
                match self.objs.get(&id) {
                    Some(Obj::$v(x)) => Some(x),
                    _ => None,
                }
            }
            pub fn $get_mut(&mut self, id: u32) -> Option<&mut $t> {
                match self.objs.get_mut(&id) {
                    Some(Obj::$v(x)) => Some(x),
                    _ => None,
                }
            }
        }
    };
}
obj!(sema, sema_mut, Sema, Sema);
obj!(evf, evf_mut, Evf, Evf);
obj!(mutex, mutex_mut, Mutex, Mutex);
obj!(lwmutex, lwmutex_mut, LwMutex, LwMutex);
obj!(mbx, mbx_mut, Mbx, Mbx);
obj!(pipe, pipe_mut, Pipe, Pipe);
obj!(fpl, fpl_mut, Fpl, Fpl);
obj!(vpl, vpl_mut, Vpl, Vpl);
obj!(tls, tls_mut, Tls, Tls);
obj!(callback, callback_mut, Callback, Callback);

fn cut(s: String) -> String {
    s.chars().take(31).collect()
}

/// Attente autorisée ? (erreur posée sinon). Appelée après les contrôles de paramètres.
fn may_wait(p: &mut Psp) -> bool {
    p.can_wait()
}

impl Psp {
    /// Réveille tous les fils en attente de l'objet avec ce code ; rend leur nombre.
    fn wake_all(&mut self, kind: W, id: u32, v: u32) -> u32 {
        let l = self.waiters(kind, id, false);
        let n = l.len() as u32;
        // Attentes suspendues par un rappel : issue connue à leur reprise.
        for o in self.objs.values_mut() {
            if let Obj::Thread(t) = o {
                for f in t.frames.iter_mut().filter(|f| f.wait.kind == kind && f.wait.id == id) {
                    f.wait.result = Some(v);
                }
            }
        }
        for t in l {
            let w = self.thread(t).map(|t| t.wait.clone());
            self.wake(t, v);
            if let Some(w) = w {
                self.wait_outputs(&w);
            }
        }
        n
    }
    /// Sorties d'une attente qui n'aboutit pas.
    fn wait_outputs(&mut self, w: &Wait) {
        match w.kind {
            W::Evf => {
                if w.d[2] != 0 {
                    let c = self.evf(w.id).map(|e| e.cur).unwrap_or(0);
                    self.mem.w32(w.d[2], c);
                }
            }
            W::PipeSend | W::PipeRecv => {
                if w.d[3] != 0 {
                    self.mem.w32(w.d[3], w.d[2]);
                }
            }
            _ => {}
        }
    }
    /// Un fil a quitté une file sans être servi : les suivants peuvent l'être.
    pub fn on_wait_end(&mut self, w: &Wait, _th: u32) {
        self.wait_outputs(w);
        match w.kind {
            W::Sema | W::PipeSend | W::PipeRecv | W::Fpl | W::Vpl | W::Evf => self.poke(w.kind, w.id),
            W::LwMutex => {
                let n = self.count_waiters(W::LwMutex, w.id);
                if let Some(work) = self.lwmutex(w.id).map(|m| m.work) {
                    self.mem.w32(work + 12, n);
                }
            }
            _ => {}
        }
    }

    pub fn sema_process(&mut self, id: u32) {
        let Some(prio) = self.sema(id).map(|s| s.attr & 0x100 != 0) else { return };
        for th in self.waiters(W::Sema, id, prio) {
            let want = self.thread(th).unwrap().wait.d[0] as i32;
            let Some(s) = self.sema_mut(id) else { return };
            if s.cur >= want {
                s.cur -= want;
                self.wake(th, 0);
            }
        }
    }
    pub fn evf_process(&mut self, id: u32) {
        for th in self.waiters(W::Evf, id, false) {
            let d = self.thread(th).unwrap().wait.d;
            let Some(e) = self.evf_mut(id) else { return };
            let out = e.cur;
            if evf_match(e, d[0], d[1]) {
                if d[2] != 0 {
                    self.mem.w32(d[2], out);
                }
                self.wake(th, 0);
            }
        }
    }
    pub fn mutex_process(&mut self, id: u32) {
        let Some(m) = self.mutex(id) else { return };
        if m.level > 0 {
            return;
        }
        let prio = m.attr & 0x100 != 0;
        if let Some(&th) = self.waiters(W::Mutex, id, prio).first() {
            let n = self.thread(th).unwrap().wait.d[0] as i32;
            let m = self.mutex_mut(id).unwrap();
            m.level = n;
            m.owner = th;
            self.wake(th, 0);
        }
    }
    pub fn mutex_release_all(&mut self, th: u32) {
        let mut l: Vec<u32> = self.objs.iter().filter_map(|(&id, o)| matches!(o, Obj::Mutex(m) if m.owner == th && m.level > 0).then_some(id)).collect();
        l.sort();
        for id in l {
            let m = self.mutex_mut(id).unwrap();
            m.level = 0;
            m.owner = u32::MAX;
            self.mutex_process(id);
        }
    }
    pub fn lwmutex_process(&mut self, id: u32) {
        let Some(m) = self.lwmutex(id) else { return };
        let (work, prio) = (m.work, m.attr & 0x100 != 0);
        if self.mem.r32(work) as i32 > 0 {
            return;
        }
        let l = self.waiters(W::LwMutex, id, prio);
        if let Some(&th) = l.first() {
            let n = self.thread(th).unwrap().wait.d[0];
            self.mem.w32(work, n);
            self.mem.w32(work + 4, th);
            self.mem.w32(work + 12, l.len() as u32 - 1);
            self.wake(th, 0);
        }
    }
    pub fn mbx_process(&mut self, id: u32) {
        let Some(m) = self.mbx(id) else { return };
        let prio = m.attr & 0x100 != 0;
        for th in self.waiters(W::Mbx, id, prio) {
            let Some(pk) = self.mbx_mut(id).and_then(|m| m.list.pop_front()) else { return };
            let d = self.thread(th).unwrap().wait.d;
            self.mem.w32(d[0], pk);
            self.mbx_relink(id);
            self.wake(th, 0);
        }
    }
    /// Chaînage des messages en mémoire (liste circulaire).
    fn mbx_relink(&mut self, id: u32) {
        let Some(l) = self.mbx(id).map(|m| m.list.clone()) else { return };
        for i in 0..l.len() {
            self.mem.w32(l[i], l[(i + 1) % l.len()]);
        }
    }

    /// Transfère ce qui peut l'être entre émetteurs, tampon et récepteurs.
    pub fn pipe_process(&mut self, id: u32) {
        loop {
            let Some(p) = self.pipe(id) else { return };
            let (sp, rp) = (p.attr & 0x100 != 0, p.attr & 0x1000 != 0);
            let mut progress = false;
            // Récepteurs servis depuis le tampon.
            if !self.pipe(id).unwrap().buf.is_empty() {
                if let Some(&th) = self.waiters(W::PipeRecv, id, rp).first() {
                    let d = self.thread(th).unwrap().wait.d;
                    progress |= self.pipe_fill(id, th, d);
                }
            }
            // Émetteurs : vers un récepteur si le tampon est vide, sinon vers le tampon.
            if let Some(&th) = self.waiters(W::PipeSend, id, sp).first() {
                let d = self.thread(th).unwrap().wait.d;
                let left = (d[1] & 0x7FFF_FFFF) - d[2];
                let empty = self.pipe(id).unwrap().buf.is_empty();
                let recv = self.waiters(W::PipeRecv, id, rp).first().copied();
                if let (true, Some(r)) = (empty, recv) {
                    let rd = self.thread(r).unwrap().wait.d;
                    let room = (rd[1] & 0x7FFF_FFFF) - rd[2];
                    let n = left.min(room);
                    let data = self.mem.slice(d[0] + d[2], n).to_vec();
                    self.mem.write(rd[0] + rd[2], &data);
                    self.thread_mut(r).unwrap().wait.d[2] += n;
                    self.thread_mut(th).unwrap().wait.d[2] += n;
                    self.pipe_done(r);
                    self.pipe_done(th);
                    progress |= n > 0;
                } else {
                    let p = self.pipe(id).unwrap();
                    let free = p.size - p.buf.len() as u32;
                    let asap = d[1] >> 31 != 0;
                    let n = left.min(free);
                    let total = d[1] & 0x7FFF_FFFF;
                    // Un envoi entier attend d'avoir toute la place, s'il peut tenir dans le tampon.
                    if n > 0 && (asap || n == left || total > p.size) {
                        let data = self.mem.slice(d[0] + d[2], n).to_vec();
                        self.pipe_mut(id).unwrap().buf.extend(data);
                        self.thread_mut(th).unwrap().wait.d[2] += n;
                        self.pipe_done(th);
                        progress = true;
                    }
                }
            }
            if !progress {
                return;
            }
        }
    }
    fn pipe_fill(&mut self, id: u32, th: u32, d: [u32; 4]) -> bool {
        let want = (d[1] & 0x7FFF_FFFF) - d[2];
        let p = self.pipe_mut(id).unwrap();
        let n = want.min(p.buf.len() as u32);
        let asap = d[1] >> 31 != 0;
        if n == 0 || (!asap && n < want && d[1] & 0x7FFF_FFFF <= p.size) {
            return false;
        }
        let data: Vec<u8> = p.buf.drain(..n as usize).collect();
        self.mem.write(d[0] + d[2], &data);
        self.thread_mut(th).unwrap().wait.d[2] += n;
        self.pipe_done(th);
        true
    }
    fn pipe_done(&mut self, th: u32) {
        let w = self.thread(th).unwrap().wait.clone();
        let (total, asap) = (w.d[1] & 0x7FFF_FFFF, w.d[1] >> 31 != 0);
        if w.d[2] == total || (asap && w.d[2] > 0) {
            if w.d[3] != 0 {
                self.mem.w32(w.d[3], w.d[2]);
            }
            self.wake(th, 0);
        }
    }

    fn fpl_take(&mut self, id: u32) -> Option<u32> {
        let f = self.fpl_mut(id)?;
        for k in 0..f.n as usize {
            let i = (f.next + k) % f.n as usize;
            if !f.used[i] {
                f.used[i] = true;
                f.next = (i + 1) % f.n as usize;
                return Some(f.addr + f.step * i as u32);
            }
        }
        None
    }
    pub fn fpl_process(&mut self, id: u32) {
        let Some(prio) = self.fpl(id).map(|f| f.attr & 0x100 != 0) else { return };
        for th in self.waiters(W::Fpl, id, prio) {
            let Some(a) = self.fpl_take(id) else { return };
            let d = self.thread(th).unwrap().wait.d;
            self.mem.w32(d[0], a);
            self.wake(th, 0);
        }
    }
    pub fn vpl_process(&mut self, id: u32) {
        let Some(prio) = self.vpl(id).map(|f| f.attr & 0x100 != 0) else { return };
        for th in self.waiters(W::Vpl, id, prio) {
            let d = self.thread(th).unwrap().wait.d;
            let Some(a) = self.vpl_mut(id).and_then(|v| vpl_alloc(v, d[1])) else { return };
            self.mem.w32(d[0], a);
            self.wake(th, 0);
        }
    }
    fn tls_take(&mut self, id: u32, th: u32) -> Option<u32> {
        let f = self.tls_mut(id)?;
        for k in 0..f.n as usize {
            let i = (f.next + k) % f.n as usize;
            if f.used[i] == 0 {
                f.used[i] = th;
                f.next = (i + 1) % f.n as usize;
                let (a, n) = (f.addr + f.step * i as u32, f.bsize);
                self.mem.slice(a, n).fill(0);
                return Some(a);
            }
        }
        None
    }
    pub fn tls_process(&mut self, id: u32) {
        let Some(prio) = self.tls(id).map(|f| f.attr & 0x100 != 0) else { return };
        for th in self.waiters(W::Tls, id, prio) {
            let Some(a) = self.tls_take(id, th) else { return };
            let out = self.thread(th).unwrap().wait.d[0];
            if out != 0 {
                self.mem.w32(out, a);
            }
            self.wake(th, if out != 0 { 0 } else { a });
        }
    }
    pub fn tls_thread_gone(&mut self, th: u32) {
        let mut l: Vec<u32> = self.objs.iter().filter_map(|(&i, o)| matches!(o, Obj::Tls(t) if t.used.contains(&th)).then_some(i)).collect();
        l.sort();
        for id in l {
            let t = self.tls_mut(id).unwrap();
            for u in t.used.iter_mut().filter(|u| **u == th) {
                *u = 0;
            }
            self.tls_process(id);
        }
    }

    // --- Alarmes et minuteurs ---

    pub fn alarm_fire(&mut self, id: u32, gen: u64) {
        if let Some(Obj::Alarm(a)) = self.objs.get(&id) {
            if a.gen == gen {
                let c = IntrCall { entry: a.func, args: [a.arg, 0, 0, 0], gp: a.gp, done: IntrDone::Alarm(id) };
                self.queue_intr(c);
            }
        }
    }
    pub fn alarm_returned(&mut self, id: u32, v: u32) {
        let now = self.now_us();
        if let Some(Obj::Alarm(a)) = self.objs.get_mut(&id) {
            if (v as i32) > 0 {
                let v = v.max(1) as u64;
                a.at = now + v;
                a.gen += 1;
                let g = a.gen;
                self.schedule_us(v, Ev::Alarm(id, g));
            } else {
                self.objs.remove(&id);
            }
        }
    }
    fn vt_now(&self, v: &VTimer) -> u64 {
        if v.active {
            v.cur + (self.now_us() - v.base)
        } else {
            v.cur
        }
    }
    fn vt_schedule(&mut self, id: u32) {
        let now = self.now_us();
        if let Some(Obj::VTimer(v)) = self.objs.get_mut(&id) {
            v.gen += 1;
            if v.active && v.func != 0 {
                let t = v.cur + (now - v.base);
                let d = v.sched.saturating_sub(t);
                let g = v.gen;
                if d < 1 << 40 {
                    self.schedule_us(d.max(1), Ev::VTimer(id, g));
                }
            }
        }
    }
    pub fn vtimer_fire(&mut self, id: u32, gen: u64) {
        let Some(Obj::VTimer(v)) = self.objs.get(&id) else { return };
        if v.gen != gen {
            return;
        }
        let (func, arg, gp, sched) = (v.func, v.arg, v.gp, v.sched);
        let now = self.vt_now(v);
        // Temps prévu et courant, passés par adresse.
        let at = INTR_STACK + 0x40;
        self.mem.w64(at, sched);
        self.mem.w64(at + 8, now);
        self.queue_intr(IntrCall { entry: func, args: [id, at, at + 8, arg], gp, done: IntrDone::VTimer(id, gen) });
    }
    pub fn vtimer_returned(&mut self, id: u32, gen: u64, v0: u32) {
        if let Some(Obj::VTimer(v)) = self.objs.get_mut(&id) {
            if v.gen != gen {
                return;
            }
            if v0 == 0 {
                v.func = 0;
                v.gen += 1;
            } else {
                v.sched += v0 as u64;
                self.vt_schedule(id);
            }
        }
    }
}

fn evf_match(e: &mut Evf, bits: u32, mode: u32) -> bool {
    let hit = if mode & 1 != 0 { e.cur & bits != 0 } else { e.cur & bits == bits };
    if hit {
        if mode & 0x20 != 0 {
            e.cur &= !bits;
        }
        if mode & 0x10 != 0 {
            e.cur = 0;
        }
    }
    hit
}

// --- Sémaphores ---

fn sema_create(p: &mut Psp) {
    let Some(name) = p.mem.cstr(p.a(0)).filter(|_| p.a(0) != 0) else { return p.ret(err::ERROR) };
    if p.a(1) >= 0x200 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    let s = Sema { name: cut(name), attr: p.a(1), init: p.a(2) as i32, cur: p.a(2) as i32, max: p.a(3) as i32 };
    let id = p.new_obj(Obj::Sema(s));
    p.ret(id);
}
fn sema_delete(p: &mut Psp) {
    let id = p.a(0);
    if p.sema(id).is_none() {
        return p.ret(err::UNKNOWN_SEMID);
    }
    p.ret(0);
    p.objs.remove(&id);
    p.wake_all(W::Sema, id, err::WAIT_DELETE);
}
fn sema_signal(p: &mut Psp) {
    let (id, n) = (p.a(0), p.a(1) as i32);
    let w = p.count_waiters(W::Sema, id) as i32;
    let Some(s) = p.sema_mut(id) else { return p.ret(err::UNKNOWN_SEMID) };
    if s.cur as i64 + n as i64 - w as i64 > s.max as i64 {
        return p.ret(err::SEMA_OVF);
    }
    s.cur = s.cur.wrapping_add(n);
    p.ret(0);
    p.sema_process(id);
}
fn sema_wait(p: &mut Psp, cb: bool) {
    let (id, n, t) = (p.a(0), p.a(1) as i32, p.a(2));
    if n <= 0 {
        return p.ret(err::ILLEGAL_COUNT);
    }
    if p.in_intr.is_some() {
        return p.ret(err::ILLEGAL_CONTEXT);
    }
    let w = p.count_waiters(W::Sema, id);
    let dis = !p.dispatch || !p.intr_enabled;
    let Some(s) = p.sema_mut(id) else { return p.ret(err::UNKNOWN_SEMID) };
    if dis {
        return p.ret(err::CAN_NOT_WAIT);
    }
    if n > s.max {
        return p.ret(err::ILLEGAL_COUNT);
    }
    let pend = cb && p.has_callback(p.cur);
    let s = p.sema_mut(id).unwrap();
    if s.cur >= n && w == 0 {
        s.cur -= n;
        p.ret(0);
        if pend {
            after_cb(p);
        }
        return;
    }
    p.wait(W::Sema, id, [n as u32, 0, 0, 0], t, cb);
}
fn sema_poll(p: &mut Psp) {
    let (id, n) = (p.a(0), p.a(1) as i32);
    if n <= 0 {
        return p.ret(err::ILLEGAL_COUNT);
    }
    let w = p.count_waiters(W::Sema, id);
    let Some(s) = p.sema_mut(id) else { return p.ret(err::UNKNOWN_SEMID) };
    if s.cur >= n && w == 0 {
        s.cur -= n;
        p.ret(0);
    } else {
        p.ret(err::SEMA_ZERO);
    }
}
fn sema_cancel(p: &mut Psp) {
    let (id, n, out) = (p.a(0), p.a(1) as i32, p.a(2));
    let Some(s) = p.sema_mut(id) else { return p.ret(err::UNKNOWN_SEMID) };
    if n > s.max {
        return p.ret(err::ILLEGAL_COUNT);
    }
    s.cur = if n < 0 { s.init } else { n };
    p.ret(0);
    let k = p.wake_all(W::Sema, id, err::WAIT_CANCEL);
    if out != 0 {
        p.mem.w32(out, k);
    }
}
fn sema_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let n = p.count_waiters(W::Sema, id);
    let Some(s) = p.sema(id) else { return p.ret(err::UNKNOWN_SEMID) };
    let r = Rec::new(56).name(&s.name).u(s.attr).u(s.init as u32).u(s.cur as u32).u(s.max as u32).u(n);
    put_struct(p, at, &r.0);
    p.ret(0);
}

// --- Drapeaux ---

fn evf_create(p: &mut Psp) {
    let Some(name) = p.mem.cstr(p.a(0)).filter(|_| p.a(0) != 0) else { return p.ret(err::ERROR) };
    let a = p.a(1);
    if a & 0x100 != 0 || a >= 0x300 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    let e = Evf { name: cut(name), attr: a, init: p.a(2), cur: p.a(2) };
    let id = p.new_obj(Obj::Evf(e));
    p.ret(id);
}
fn evf_delete(p: &mut Psp) {
    let id = p.a(0);
    if p.evf(id).is_none() {
        return p.ret(err::UNKNOWN_EVFID);
    }
    p.ret(0);
    p.wake_all(W::Evf, id, err::WAIT_DELETE);
    p.objs.remove(&id);
}
fn evf_set(p: &mut Psp) {
    let (id, b) = (p.a(0), p.a(1));
    let Some(e) = p.evf_mut(id) else { return p.ret(err::UNKNOWN_EVFID) };
    e.cur |= b;
    p.ret(0);
    p.evf_process(id);
}
fn evf_clear(p: &mut Psp) {
    let (id, b) = (p.a(0), p.a(1));
    let Some(e) = p.evf_mut(id) else { return p.ret(err::UNKNOWN_EVFID) };
    e.cur &= b;
    p.ret(0);
}
fn evf_wait(p: &mut Psp, cb: bool) {
    let (id, bits, mode, out, t) = (p.a(0), p.a(1), p.a(2), p.a(3), p.a(4));
    if mode & !0x31 != 0 {
        return p.ret(err::ILLEGAL_MODE);
    }
    if bits == 0 {
        return p.ret(err::EVF_ILPAT);
    }
    if p.in_intr.is_some() {
        return p.ret(err::ILLEGAL_CONTEXT);
    }
    let w = p.count_waiters(W::Evf, id);
    let dis = !p.dispatch || !p.intr_enabled;
    let Some(e) = p.evf_mut(id) else { return p.ret(err::UNKNOWN_EVFID) };
    if dis {
        return p.ret(err::CAN_NOT_WAIT);
    }
    if e.attr & 0x200 == 0 && w > 0 {
        return p.ret(err::EVF_MULTI);
    }
    let old = e.cur;
    if evf_match(e, bits, mode) {
        if out != 0 {
            p.mem.w32(out, old);
        }
        p.ret(0);
        if cb {
            after_cb(p);
        }
        return;
    }
    p.wait(W::Evf, id, [bits, mode, out, 0], t, cb);
}
fn evf_poll(p: &mut Psp) {
    let (id, bits, mode, out) = (p.a(0), p.a(1), p.a(2), p.a(3));
    if mode & !0x31 != 0 || mode & 0x30 == 0x30 {
        return p.ret(err::ILLEGAL_MODE);
    }
    if bits == 0 {
        return p.ret(err::EVF_ILPAT);
    }
    let w = p.count_waiters(W::Evf, id);
    let Some(e) = p.evf_mut(id) else { return p.ret(err::UNKNOWN_EVFID) };
    if e.attr & 0x200 == 0 && w > 0 {
        return p.ret(err::EVF_MULTI);
    }
    let old = e.cur;
    let hit = evf_match(e, bits, mode);
    if out != 0 {
        p.mem.w32(out, old);
    }
    p.ret(if hit { 0 } else { err::EVF_COND });
}
fn evf_cancel(p: &mut Psp) {
    let (id, pat, out) = (p.a(0), p.a(1), p.a(2));
    let Some(e) = p.evf_mut(id) else { return p.ret(err::UNKNOWN_EVFID) };
    e.cur = pat;
    p.ret(0);
    let k = p.wake_all(W::Evf, id, err::WAIT_CANCEL);
    if out != 0 {
        p.mem.w32(out, k);
    }
}
fn evf_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let n = p.count_waiters(W::Evf, id);
    let Some(e) = p.evf(id) else { return p.ret(err::UNKNOWN_EVFID) };
    let r = Rec::new(52).name(&e.name).u(e.attr).u(e.init).u(e.cur).u(n);
    put_struct(p, at, &r.0);
    p.ret(0);
}

// --- Mutex ---

fn mutex_create(p: &mut Psp) {
    let Some(name) = p.mem.cstr(p.a(0)).filter(|_| p.a(0) != 0) else { return p.ret(err::ERROR) };
    let (attr, n) = (p.a(1), p.a(2) as i32);
    if attr & !0xBFF != 0 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    if n < 0 || (n > 1 && attr & 0x200 == 0) {
        return p.ret(err::ILLEGAL_COUNT);
    }
    let owner = if n > 0 { p.cur } else { u32::MAX };
    let id = p.new_obj(Obj::Mutex(Mutex { name: cut(name), attr, init: n, level: n, owner }));
    p.ret(id);
}
fn mutex_delete(p: &mut Psp) {
    let id = p.a(0);
    if p.mutex(id).is_none() {
        return p.ret(err::MUTEX_NOT_FOUND);
    }
    p.ret(0);
    p.objs.remove(&id);
    p.wake_all(W::Mutex, id, err::WAIT_DELETE);
}
/// Contrôles communs : Ok(vrai) si le verrou est pris tout de suite.
fn mutex_try(p: &mut Psp, id: u32, n: i32) -> Result<bool, u32> {
    let cur = p.cur;
    let Some(m) = p.mutex_mut(id) else { return Err(err::MUTEX_NOT_FOUND) };
    if n <= 0 || (n > 1 && m.attr & 0x200 == 0) {
        return Err(err::ILLEGAL_COUNT);
    }
    if m.level > 0 && m.owner == cur {
        if m.attr & 0x200 == 0 {
            return Err(err::MUTEX_RECURSIVE);
        }
        if m.level.checked_add(n).is_none() {
            return Err(err::MUTEX_OVF);
        }
        m.level += n;
        return Ok(true);
    }
    if m.level as i64 + n as i64 > i32::MAX as i64 {
        return Err(err::MUTEX_OVF);
    }
    if m.level == 0 {
        m.level = n;
        m.owner = cur;
        return Ok(true);
    }
    Ok(false)
}
fn mutex_lock(p: &mut Psp, cb: bool) {
    let (id, n, t) = (p.a(0), p.a(1) as i32, p.a(2));
    if p.in_intr.is_some() {
        return p.ret(err::ILLEGAL_CONTEXT);
    }
    match mutex_try(p, id, n) {
        Err(e) => p.ret(e),
        Ok(true) => {
            p.ret(0);
            if cb {
                after_cb(p);
            }
        }
        Ok(false) => {
            if may_wait(p) {
                p.wait(W::Mutex, id, [n as u32, 0, 0, 0], t, cb);
            }
        }
    }
}
fn mutex_trylock(p: &mut Psp) {
    let (id, n) = (p.a(0), p.a(1) as i32);
    match mutex_try(p, id, n) {
        Err(e) => p.ret(e),
        Ok(true) => p.ret(0),
        Ok(false) => p.ret(err::MUTEX_LOCKED),
    }
}
fn mutex_unlock(p: &mut Psp) {
    let (id, n) = (p.a(0), p.a(1) as i32);
    let cur = p.cur;
    let Some(m) = p.mutex_mut(id) else { return p.ret(err::MUTEX_NOT_FOUND) };
    if n <= 0 || (n > 1 && m.attr & 0x200 == 0) {
        return p.ret(err::ILLEGAL_COUNT);
    }
    if m.level == 0 || m.owner != cur {
        return p.ret(err::MUTEX_UNLOCKED);
    }
    if m.level < n {
        return p.ret(err::MUTEX_UDF);
    }
    m.level -= n;
    p.ret(0);
    if p.mutex(id).unwrap().level == 0 {
        p.mutex_mut(id).unwrap().owner = u32::MAX;
        p.mutex_process(id);
    }
}
fn mutex_cancel(p: &mut Psp) {
    let (id, n, out) = (p.a(0), p.a(1) as i32, p.a(2));
    let cur = p.cur;
    let Some(m) = p.mutex_mut(id) else { return p.ret(err::MUTEX_NOT_FOUND) };
    if n > 0 && m.attr & 0x200 == 0 && n > 1 {
        return p.ret(err::ILLEGAL_COUNT);
    }
    if n <= 0 {
        m.level = if n < 0 { m.init } else { 0 };
        m.owner = if n < 0 && m.init > 0 { cur } else { u32::MAX };
        if m.level == 0 {
            m.owner = u32::MAX;
        }
    } else {
        m.level = n;
        m.owner = cur;
    }
    p.ret(0);
    let k = p.wake_all(W::Mutex, id, err::WAIT_CANCEL);
    if out != 0 {
        p.mem.w32(out, k);
    }
}
fn mutex_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let n = p.count_waiters(W::Mutex, id);
    let Some(m) = p.mutex(id) else { return p.ret(err::MUTEX_NOT_FOUND) };
    let r = Rec::new(56).name(&m.name).u(m.attr).u(m.init as u32).u(m.level as u32).u(if m.level > 0 { m.owner } else { u32::MAX }).u(n);
    put_struct(p, at, &r.0);
    p.ret(0);
}

// --- Mutex légers ---

fn lw_create(p: &mut Psp) {
    let (work, name, attr, n) = (p.a(0), p.a(1), p.a(2), p.a(3) as i32);
    let Some(name) = p.mem.cstr(name).filter(|_| name != 0) else { return p.ret(err::ERROR) };
    if attr >= 0x400 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    if n < 0 || (n > 1 && attr & 0x200 == 0) {
        return p.ret(err::ILLEGAL_COUNT);
    }
    let id = p.new_obj(Obj::LwMutex(LwMutex { name: cut(name), attr, init: n, work }));
    p.mem.w32(work, n as u32);
    let owner = if n > 0 { p.cur } else { 0 };
    p.mem.w32(work + 4, owner);
    p.mem.w32(work + 8, attr);
    p.mem.w32(work + 12, 0);
    p.mem.w32(work + 16, id);
    p.mem.w32(work + 20, 0);
    p.mem.w32(work + 24, 0);
    p.mem.w32(work + 28, 0);
    p.ret(0);
}
fn lw_delete(p: &mut Psp) {
    let work = p.a(0);
    if work == 0 || !p.mem.valid(work) {
        return p.ret(err::ILLEGAL_ADDR);
    }
    let id = p.mem.r32(work + 16);
    if p.lwmutex(id).is_none() {
        return p.ret(err::LWMUTEX_NOT_FOUND);
    }
    p.ret(0);
    p.objs.remove(&id);
    p.wake_all(W::LwMutex, id, err::WAIT_DELETE);
    p.mem.w32(work, 0);
    p.mem.w32(work + 4, u32::MAX);
    p.mem.w32(work + 16, u32::MAX);
}
fn lw_try(p: &mut Psp, work: u32, n: i32) -> Result<bool, u32> {
    if !p.mem.valid(work) {
        return Err(err::ILLEGAL_ADDR);
    }
    let (level, owner, attr, id) = (p.mem.r32(work) as i32, p.mem.r32(work + 4), p.mem.r32(work + 8), p.mem.r32(work + 16));
    if n <= 0 || (n > 1 && attr & 0x200 == 0) {
        return Err(err::ILLEGAL_COUNT);
    }
    if level as i64 + n as i64 > i32::MAX as i64 {
        return Err(err::LWMUTEX_OVF);
    }
    if id == u32::MAX {
        return Err(err::LWMUTEX_NOT_FOUND);
    }
    if level == 0 {
        p.mem.w32(work, n as u32);
        p.mem.w32(work + 4, p.cur);
        return Ok(true);
    }
    if owner == p.cur {
        if attr & 0x200 == 0 {
            return Err(err::LWMUTEX_RECURSIVE);
        }
        p.mem.w32(work, (level + n) as u32);
        return Ok(true);
    }
    Ok(false)
}
fn lw_lock(p: &mut Psp, cb: bool) {
    let (work, n, t) = (p.a(0), p.a(1) as i32, p.a(2));
    match lw_try(p, work, n) {
        Err(e) => p.ret(e),
        Ok(true) => {
            p.ret(0);
            if cb {
                after_cb(p);
            }
        }
        Ok(false) => {
            if may_wait(p) {
                let id = p.mem.r32(work + 16);
                if p.lwmutex(id).is_none() {
                    return p.ret(err::LWMUTEX_NOT_FOUND);
                }
                p.mem.w32(work + 12, p.mem.r32(work + 12) + 1);
                p.wait(W::LwMutex, id, [n as u32, 0, 0, 0], t, cb);
            }
        }
    }
}
fn lw_trylock(p: &mut Psp, code: u32) {
    let (work, n) = (p.a(0), p.a(1) as i32);
    match lw_try(p, work, n) {
        Ok(true) => p.ret(0),
        Ok(false) => p.ret(code),
        Err(e) => p.ret(if code == err::MUTEX_LOCKED && e != err::ILLEGAL_ADDR { code } else { e }),
    }
}
fn lw_unlock(p: &mut Psp) {
    let (work, n) = (p.a(0), p.a(1) as i32);
    if !p.mem.valid(work) {
        return p.ret(err::ILLEGAL_ADDR);
    }
    let (level, owner, attr, id) = (p.mem.r32(work) as i32, p.mem.r32(work + 4), p.mem.r32(work + 8), p.mem.r32(work + 16));
    if n <= 0 || (n > 1 && attr & 0x200 == 0) {
        return p.ret(err::ILLEGAL_COUNT);
    }
    if id == u32::MAX {
        return p.ret(err::LWMUTEX_NOT_FOUND);
    }
    if level == 0 || owner != p.cur {
        return p.ret(err::LWMUTEX_UNLOCKED);
    }
    if level < n {
        return p.ret(err::LWMUTEX_UDF);
    }
    p.mem.w32(work, (level - n) as u32);
    p.ret(0);
    if level == n {
        p.mem.w32(work + 4, 0);
        p.lwmutex_process(id);
    }
}
fn lw_refer(p: &mut Psp, by_work: bool) {
    let (x, at) = (p.a(0), p.a(1));
    if by_work && !p.mem.valid(x) {
        return p.ret(err::ILLEGAL_ADDR);
    }
    let id = if by_work { p.mem.r32(x + 16) } else { x };
    let n = p.count_waiters(W::LwMutex, id);
    let Some(m) = p.lwmutex(id) else { return p.ret(err::LWMUTEX_NOT_FOUND) };
    let (l, o) = (p.mem.r32(m.work), p.mem.r32(m.work + 4));
    let r = Rec::new(64).name(&m.name).u(m.attr).u(id).u(m.work).u(m.init as u32).u(l).u(if l > 0 { o } else { u32::MAX }).u(n);
    put_struct(p, at, &r.0);
    p.ret(0);
}

// --- Boîtes de messages ---

fn mbx_create(p: &mut Psp) {
    let Some(name) = p.mem.cstr(p.a(0)).filter(|_| p.a(0) != 0) else { return p.ret(err::ERROR) };
    let a = p.a(1);
    if a & !0x5FF != 0 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    let id = p.new_obj(Obj::Mbx(Mbx { name: cut(name), attr: a, list: VecDeque::new() }));
    p.ret(id);
}
fn mbx_delete(p: &mut Psp) {
    let id = p.a(0);
    if p.mbx(id).is_none() {
        return p.ret(err::UNKNOWN_MBXID);
    }
    p.ret(0);
    p.objs.remove(&id);
    p.wake_all(W::Mbx, id, err::WAIT_DELETE);
}
fn mbx_send(p: &mut Psp) {
    let (id, pk) = (p.a(0), p.a(1));
    let mem = p.mem;
    let Some(m) = p.mbx_mut(id) else { return p.ret(err::UNKNOWN_MBXID) };
    if !mem.valid(pk) {
        return p.ret(0x8000_0103);
    }
    if m.list.contains(&pk) {
        return p.ret(err::MBOX_DUP);
    }
    let prio = mem.r8(pk + 4);
    if m.attr & 0x400 != 0 {
        let at = m.list.iter().position(|&x| mem.r8(x + 4) > prio).unwrap_or(m.list.len());
        m.list.insert(at, pk);
    } else {
        m.list.push_back(pk);
    }
    p.ret(0);
    if p.count_waiters(W::Mbx, id) == 0 {
        p.mbx_relink(id);
    }
    p.mbx_process(id);
}
fn mbx_recv(p: &mut Psp, poll: bool, cb: bool) {
    let (id, out, t) = (p.a(0), p.a(1), p.a(2));
    if !poll && p.in_intr.is_some() {
        return p.ret(err::ILLEGAL_CONTEXT);
    }
    let dis = !poll && (!p.dispatch || !p.intr_enabled);
    let Some(m) = p.mbx_mut(id) else { return p.ret(err::UNKNOWN_MBXID) };
    if dis {
        return p.ret(err::CAN_NOT_WAIT);
    }
    if let Some(pk) = m.list.pop_front() {
        p.mem.w32(out, pk);
        p.mbx_relink(id);
        p.ret(0);
        if cb {
            after_cb(p);
        }
        return;
    }
    if poll {
        return p.ret(err::MBOX_NOMSG);
    }
    p.wait(W::Mbx, id, [out, 0, 0, 0], t, cb);
}
fn mbx_cancel(p: &mut Psp) {
    let (id, out) = (p.a(0), p.a(1));
    if p.mbx(id).is_none() {
        return p.ret(err::UNKNOWN_MBXID);
    }
    p.ret(0);
    let k = p.wake_all(W::Mbx, id, err::WAIT_CANCEL);
    if out != 0 {
        p.mem.w32(out, k);
    }
}
fn mbx_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let n = p.count_waiters(W::Mbx, id);
    let Some(m) = p.mbx(id) else { return p.ret(err::UNKNOWN_MBXID) };
    let r = Rec::new(52).name(&m.name).u(m.attr).u(n).u(m.list.len() as u32).u(m.list.front().copied().unwrap_or(0));
    put_struct(p, at, &r.0);
    p.ret(0);
}

// --- Tubes de messages ---

fn partition(v: u32) -> Result<(), u32> {
    match v {
        2 | 6 => Ok(()),
        1..=5 => Err(0x8002_00D1),
        _ => Err(err::ILLEGAL_ARGUMENT),
    }
}
fn pipe_create(p: &mut Psp) {
    let Some(name) = p.mem.cstr(p.a(0)).filter(|_| p.a(0) != 0) else { return p.ret(err::NO_MEMORY) };
    let (part, attr, size) = (p.a(1), p.a(2), p.a(3));
    if let Err(e) = partition(part) {
        return p.ret(e);
    }
    if attr & !0x51FF != 0 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    let mut mem = 0;
    if size > 0 {
        let w = if attr & 0x4000 != 0 { Where::High } else { Where::Low };
        match p.k.user.alloc(size, 256, w, "MsgPipe") {
            Some(a) if size < 0x0180_0000 => mem = a,
            _ => return p.ret(err::NO_MEMORY),
        }
    }
    let id = p.new_obj(Obj::Pipe(Pipe { name: cut(name), attr, size, buf: VecDeque::new(), mem }));
    p.ret(id);
}
fn pipe_delete(p: &mut Psp) {
    let id = p.a(0);
    let Some(m) = p.pipe(id).map(|x| x.mem) else { return p.ret(err::UNKNOWN_MPPID) };
    p.ret(0);
    p.wake_all(W::PipeSend, id, err::WAIT_DELETE);
    p.wake_all(W::PipeRecv, id, err::WAIT_DELETE);
    p.objs.remove(&id);
    if m != 0 {
        p.k.user.free(m);
    }
}
fn pipe_op(p: &mut Psp, send: bool, poll: bool, cb: bool) {
    let (id, buf, size, mode, out) = (p.a(0), p.a(1), p.a(2), p.a(3), p.a(4));
    let t = if poll { 0 } else { p.a(5) };
    let kind = if send { W::PipeSend } else { W::PipeRecv };
    if (size as i32) < 0 {
        return p.ret(err::ILLEGAL_ADDR);
    }
    if size != 0 && !p.mem.valid(buf) {
        return p.ret(err::ILLEGAL_ADDR);
    }
    if mode > 1 {
        return p.ret(err::ILLEGAL_MODE);
    }
    if !poll {
        if p.in_intr.is_some() {
            return p.ret(err::ILLEGAL_CONTEXT);
        }
        if !p.dispatch || !p.intr_enabled {
            return p.ret(err::CAN_NOT_WAIT);
        }
    }
    let Some(pp) = p.pipe(id) else { return p.ret(err::UNKNOWN_MPPID) };
    let psize = pp.size;
    if psize != 0 && size > psize {
        return p.ret(err::ILLEGAL_SIZE);
    }
    if size == 0 {
        if out != 0 {
            p.mem.w32(out, 0);
        }
        p.ret(0);
        return;
    }
    let asap = mode == 1;
    let others = p.count_waiters(kind, id) > 0;
    // Transfert immédiat si personne n'attend déjà dans le même sens.
    let done = if others { 0 } else { pipe_now(p, id, send, buf, size, asap) };
    if done == size || (asap && done > 0) {
        if out != 0 {
            p.mem.w32(out, done);
        }
        p.ret(0);
        p.pipe_process(id);
        if cb {
            after_cb(p);
        }
        return;
    }
    if poll {
        p.ret(if send { err::MPP_FULL } else { err::MPP_EMPTY });
        return;
    }
    p.wait(kind, id, [buf, size | (asap as u32) << 31, done, out], t, cb);
    p.pipe_process(id);
}
/// Part transférable tout de suite par le fil courant.
fn pipe_now(p: &mut Psp, id: u32, send: bool, buf: u32, size: u32, asap: bool) -> u32 {
    let (psize, len, attr) = {
        let x = p.pipe(id).unwrap();
        (x.size, x.buf.len() as u32, x.attr)
    };
    let mut done = 0;
    if send {
        // Place offerte : récepteurs en attente (tampon vide) puis tampon.
        let recv = if len == 0 { p.waiters(W::PipeRecv, id, attr & 0x1000 != 0) } else { Vec::new() };
        let room: u32 = recv.iter().map(|&t| p.thread(t).map(|t| (t.wait.d[1] & 0x7FFF_FFFF) - t.wait.d[2]).unwrap_or(0)).sum::<u32>() + psize - len;
        if !asap && room < size {
            // Envoi entier impossible : rien (sans tampon, ce qui peut partir part en attendant).
            if psize != 0 {
                return 0;
            }
        }
        for th in recv {
            if done == size {
                break;
            }
            let d = p.thread(th).unwrap().wait.d;
            let n = ((d[1] & 0x7FFF_FFFF) - d[2]).min(size - done);
            let data = p.mem.slice(buf + done, n).to_vec();
            p.mem.write(d[0] + d[2], &data);
            p.thread_mut(th).unwrap().wait.d[2] += n;
            done += n;
            p.pipe_done(th);
        }
        let x = p.pipe(id).unwrap();
        let n = (size - done).min(psize - x.buf.len() as u32);
        if n > 0 {
            let data = p.mem.slice(buf + done, n).to_vec();
            p.pipe_mut(id).unwrap().buf.extend(data);
            done += n;
        }
    } else {
        let send_w = p.waiters(W::PipeSend, id, attr & 0x100 != 0);
        let avail: u32 = len + send_w.iter().map(|&t| p.thread(t).map(|t| (t.wait.d[1] & 0x7FFF_FFFF) - t.wait.d[2]).unwrap_or(0)).sum::<u32>();
        if !asap && avail < size && psize != 0 {
            return 0;
        }
        let x = p.pipe_mut(id).unwrap();
        let n = size.min(x.buf.len() as u32);
        let data: Vec<u8> = x.buf.drain(..n as usize).collect();
        p.mem.write(buf, &data);
        done = n;
        for th in send_w {
            if done == size {
                break;
            }
            let d = p.thread(th).unwrap().wait.d;
            let n = ((d[1] & 0x7FFF_FFFF) - d[2]).min(size - done);
            let data = p.mem.slice(d[0] + d[2], n).to_vec();
            p.mem.write(buf + done, &data);
            p.thread_mut(th).unwrap().wait.d[2] += n;
            done += n;
            p.pipe_done(th);
        }
    }
    done
}
fn pipe_cancel(p: &mut Psp) {
    let (id, so, ro) = (p.a(0), p.a(1), p.a(2));
    let Some(x) = p.pipe_mut(id) else { return p.ret(err::UNKNOWN_MPPID) };
    x.buf.clear();
    p.ret(0);
    let s = p.wake_all(W::PipeSend, id, err::WAIT_CANCEL);
    let r = p.wake_all(W::PipeRecv, id, err::WAIT_CANCEL);
    if so != 0 {
        p.mem.w32(so, s);
    }
    if ro != 0 {
        p.mem.w32(ro, r);
    }
}
fn pipe_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let (s, r) = (p.count_waiters(W::PipeSend, id), p.count_waiters(W::PipeRecv, id));
    let Some(x) = p.pipe(id) else { return p.ret(err::UNKNOWN_MPPID) };
    let r = Rec::new(56).name(&x.name).u(x.attr).u(x.size).u(x.size - x.buf.len() as u32).u(s).u(r);
    put_struct(p, at, &r.0);
    p.ret(0);
}

// --- Réserves de blocs fixes ---

fn fpl_create(p: &mut Psp) {
    let Some(name) = p.mem.cstr(p.a(0)).filter(|_| p.a(0) != 0) else { return p.ret(err::NO_MEMORY) };
    let (part, attr, bsize, n, opt) = (p.a(1), p.a(2), p.a(3), p.a(4), p.a(5));
    if let Err(e) = partition(part) {
        return p.ret(e);
    }
    if attr & !0x41FF != 0 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    let mut align = 4;
    if opt != 0 {
        let s = p.mem.r32(opt);
        if s >= 4 {
            align = p.mem.r32(opt + 4);
        }
        if s > 8 {
            p.warn("option de FPL inconnue");
        }
        if align != 0 && !align.is_power_of_two() {
            return p.ret(err::ILLEGAL_ARGUMENT);
        }
        align = align.max(4);
    }
    if bsize == 0 || n == 0 {
        return p.ret(err::ILLEGAL_MEMSIZE);
    }
    let step = (bsize as u64 + align as u64 - 1) & !(align as u64 - 1);
    let total = step * n as u64;
    if n > 0x0FFF_FFFF || total > 0x0180_0000 {
        return p.ret(if total > u32::MAX as u64 || n as i32 <= 0 || (bsize as i32) < 0 { err::NO_MEMORY } else { err::NO_MEMORY });
    }
    let w = if attr & 0x4000 != 0 { Where::High } else { Where::Low };
    let Some(addr) = p.k.user.alloc(total as u32, align.max(256), w, "FPL") else { return p.ret(err::NO_MEMORY) };
    let id = p.new_obj(Obj::Fpl(Fpl { name: cut(name), attr, bsize, n, addr, step: step as u32, used: vec![false; n as usize], next: 0 }));
    p.ret(id);
}
fn fpl_delete(p: &mut Psp) {
    let id = p.a(0);
    let Some(a) = p.fpl(id).map(|f| f.addr) else { return p.ret(err::UNKNOWN_FPLID) };
    p.ret(0);
    p.wake_all(W::Fpl, id, err::WAIT_DELETE);
    p.objs.remove(&id);
    p.k.user.free(a);
}
fn fpl_alloc(p: &mut Psp, poll: bool, cb: bool) {
    let (id, out, t) = (p.a(0), p.a(1), p.a(2));
    if p.fpl(id).is_none() {
        return p.ret(err::UNKNOWN_FPLID);
    }
    if !poll && !may_wait(p) {
        return;
    }
    if let Some(a) = p.fpl_take(id) {
        p.mem.w32(out, a);
        p.ret(0);
        if cb {
            after_cb(p);
        }
        return;
    }
    if poll {
        return p.ret(err::NO_MEMORY);
    }
    p.wait(W::Fpl, id, [out, 0, 0, 0], t, cb);
}
fn fpl_free(p: &mut Psp) {
    let (id, a) = (p.a(0), p.a(1));
    if !p.mem.valid(a) {
        return p.ret(err::ILLEGAL_ADDR);
    }
    let Some(f) = p.fpl_mut(id) else { return p.ret(err::UNKNOWN_FPLID) };
    let i = a.wrapping_sub(f.addr) / f.step;
    if a < f.addr || i >= f.n || a != f.addr + f.step * i || !f.used[i as usize] {
        return p.ret(err::ILLEGAL_MEMBLOCK);
    }
    f.used[i as usize] = false;
    p.ret(0);
    p.fpl_process(id);
}
fn fpl_cancel(p: &mut Psp) {
    let (id, out) = (p.a(0), p.a(1));
    if p.fpl(id).is_none() {
        return p.ret(err::UNKNOWN_FPLID);
    }
    p.ret(0);
    let k = p.wake_all(W::Fpl, id, err::WAIT_CANCEL);
    if out != 0 {
        p.mem.w32(out, k);
    }
}
fn fpl_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let n = p.count_waiters(W::Fpl, id);
    let Some(f) = p.fpl(id) else { return p.ret(err::UNKNOWN_FPLID) };
    let free = f.used.iter().filter(|u| !**u).count() as u32;
    let r = Rec::new(56).name(&f.name).u(f.attr).u(f.bsize).u(f.n).u(free).u(n);
    put_struct(p, at, &r.0);
    p.ret(0);
}

// --- Réserves à blocs variables ---

/// Place prise : taille arrondie à 8, plus 8 octets d'en-tête ; pris à la fin du bloc libre.
fn vpl_alloc(v: &mut Vpl, size: u32) -> Option<u32> {
    let s = ((size + 7) & !7) + 8;
    v.heap.alloc_tail(s, "vpl").map(|a| a + 8)
}
fn vpl_create(p: &mut Psp) {
    let Some(name) = p.mem.cstr(p.a(0)).filter(|_| p.a(0) != 0) else { return p.ret(err::ERROR) };
    let (part, attr, size) = (p.a(1), p.a(2), p.a(3));
    if let Err(e) = partition(part) {
        return p.ret(e);
    }
    if attr & !0x41FF != 0 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    if size == 0 {
        return p.ret(err::ILLEGAL_MEMSIZE);
    }
    if size >= 0x8000_0000 {
        return p.ret(err::NO_MEMORY);
    }
    let size = if size <= 0x30 { 0x1000 } else { (size + 7) & !7 };
    let w = if attr & 0x4000 != 0 { Where::High } else { Where::Low };
    let Some(addr) = p.k.user.alloc(size, 256, w, "VPL") else { return p.ret(err::NO_MEMORY) };
    let pool = size - 0x20;
    let id = p.new_obj(Obj::Vpl(Vpl { name: cut(name), attr, size: pool, addr, heap: Heap::with_unit(addr + 0x18, pool, 8) }));
    p.ret(id);
}
fn vpl_delete(p: &mut Psp) {
    let id = p.a(0);
    let Some(a) = p.vpl(id).map(|f| f.addr) else { return p.ret(err::UNKNOWN_VPLID) };
    p.ret(0);
    p.wake_all(W::Vpl, id, err::WAIT_DELETE);
    p.objs.remove(&id);
    p.k.user.free(a);
}
fn vpl_allocate(p: &mut Psp, poll: bool, cb: bool) {
    let (id, size, out, t) = (p.a(0), p.a(1), p.a(2), p.a(3));
    let Some(v) = p.vpl(id) else { return p.ret(err::UNKNOWN_VPLID) };
    if size == 0 || size > v.size {
        return p.ret(err::ILLEGAL_MEMSIZE);
    }
    if !poll && !may_wait(p) {
        return;
    }
    let busy = !poll && p.count_waiters(W::Vpl, id) > 0;
    if !busy {
        if let Some(a) = p.vpl_mut(id).and_then(|v| vpl_alloc(v, size)) {
            p.mem.w32(out, a);
            p.ret(0);
            if cb {
                after_cb(p);
            }
            return;
        }
    }
    if poll {
        return p.ret(err::NO_MEMORY);
    }
    p.wait(W::Vpl, id, [out, size, 0, 0], t, cb);
}
fn vpl_free(p: &mut Psp) {
    let (id, a) = (p.a(0), p.a(1));
    if a != 0 && !p.mem.valid(a) {
        return p.ret(err::ILLEGAL_ADDR);
    }
    let Some(v) = p.vpl_mut(id) else { return p.ret(err::UNKNOWN_VPLID) };
    if !v.heap.free_exact(a.wrapping_sub(8)) {
        return p.ret(err::ILLEGAL_MEMBLOCK);
    }
    p.ret(0);
    p.vpl_process(id);
}
fn vpl_cancel(p: &mut Psp) {
    let (id, out) = (p.a(0), p.a(1));
    if p.vpl(id).is_none() {
        return p.ret(err::UNKNOWN_VPLID);
    }
    p.ret(0);
    let k = p.wake_all(W::Vpl, id, err::WAIT_CANCEL);
    if out != 0 {
        p.mem.w32(out, k);
    }
}
fn vpl_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let n = p.count_waiters(W::Vpl, id);
    let Some(v) = p.vpl(id) else { return p.ret(err::UNKNOWN_VPLID) };
    let r = Rec::new(52).name(&v.name).u(v.attr).u(v.size).u(v.heap.total_free()).u(n);
    put_struct(p, at, &r.0);
    p.ret(0);
}

// --- Mémoire propre aux fils ---

fn tls_create(p: &mut Psp) {
    let Some(name) = p.mem.cstr(p.a(0)).filter(|_| p.a(0) != 0) else { return p.ret(err::NO_MEMORY) };
    let (part, attr, bsize, n, opt) = (p.a(1), p.a(2), p.a(3), p.a(4), p.a(5));
    if attr & !0x41FF != 0 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    if let Err(e) = partition(part) {
        return p.ret(e);
    }
    if bsize == 0 || n == 0 {
        return p.ret(err::ILLEGAL_MEMSIZE);
    }
    let mut align = 4;
    if opt != 0 && p.mem.r32(opt) >= 8 {
        align = p.mem.r32(opt + 4).max(4);
        if !align.is_power_of_two() {
            return p.ret(err::ILLEGAL_ARGUMENT);
        }
    }
    let step = (bsize as u64 + align as u64 - 1) & !(align as u64 - 1);
    if step * n as u64 > 0x0180_0000 {
        return p.ret(err::NO_MEMORY);
    }
    let Some(index) = p.k.tls_used.iter().position(|u| !u) else { return p.ret(err::TOO_MANY_TLSPL) };
    let w = if attr & 0x4000 != 0 { Where::High } else { Where::Low };
    let Some(addr) = p.k.user.alloc((step * n as u64) as u32, align.max(256), w, "TLS") else { return p.ret(err::NO_MEMORY) };
    p.k.tls_used[index] = true;
    let t = Tls { name: cut(name), attr, index: index as u32, bsize, n, addr, step: step as u32, used: vec![0; n as usize], next: 0 };
    let id = (p.next_uid & !0x7F) << 3 | (index as u32) << 3 | 7;
    p.next_uid += 0x80;
    p.objs.insert(id, Obj::Tls(t));
    p.ret(id);
}
fn tls_delete(p: &mut Psp) {
    let id = p.a(0);
    let Some(t) = p.tls(id) else { return p.ret(err::UNKNOWN_TLSPL) };
    if t.used.iter().any(|&u| u != 0) {
        return p.ret(err::TLSPL_IN_USE);
    }
    let (a, i) = (t.addr, t.index);
    p.ret(0);
    p.wake_all(W::Tls, id, err::WAIT_DELETE);
    p.objs.remove(&id);
    p.k.tls_used[i as usize] = false;
    p.k.user.free(a);
}
fn tls_get(p: &mut Psp) {
    let id = p.a(0);
    let cur = p.cur;
    let Some(t) = p.tls(id) else { return p.ret(0) };
    if let Some(i) = t.used.iter().position(|&u| u == cur) {
        let a = t.addr + t.step * i as u32;
        return p.ret(a);
    }
    if let Some(a) = p.tls_take(id, cur) {
        return p.ret(a);
    }
    if p.in_intr.is_some() || !p.dispatch || !p.intr_enabled {
        return p.ret(0);
    }
    p.wait(W::Tls, id, [0; 4], 0, false);
}
/// _sceKernelAllocateTlspl : adresse écrite, attente possible avec délai.
fn tls_alloc(p: &mut Psp) {
    let (id, out, t) = (p.a(0), p.a(1), p.a(2));
    let cur = p.cur;
    let Some(tl) = p.tls(id) else { return p.ret(err::UNKNOWN_TLSPL) };
    let have = tl.used.iter().position(|&u| u == cur).map(|i| tl.addr + tl.step * i as u32);
    if let Some(a) = have.or_else(|| p.tls_take(id, cur)) {
        p.mem.w32(out, a);
        return p.ret(0);
    }
    if !may_wait(p) {
        return;
    }
    p.wait(W::Tls, id, [out, 0, 0, 0], t, false);
}
fn tls_free(p: &mut Psp) {
    let id = p.a(0);
    let cur = p.cur;
    let Some(t) = p.tls_mut(id) else { return p.ret(err::UNKNOWN_TLSPL) };
    match t.used.iter().position(|&u| u == cur) {
        Some(i) => {
            t.used[i] = 0;
            t.next = i;
            p.ret(0);
            p.tls_process(id);
        }
        None => p.ret(0),
    }
}
fn tls_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let n = p.count_waiters(W::Tls, id);
    let Some(t) = p.tls(id) else { return p.ret(err::UNKNOWN_TLSPL) };
    let free = t.used.iter().filter(|&&u| u == 0).count() as u32;
    let r = Rec::new(60).name(&t.name).u(t.attr).u(t.index).u(t.bsize).u(t.n).u(free).u(n);
    put_struct(p, at, &r.0);
    p.ret(0);
}

// --- Alarmes ---

fn alarm_set(p: &mut Psp, us: u64, func: u32, arg: u32) {
    if func == 0 || !p.mem.valid(func) {
        return p.ret(err::ILLEGAL_ADDR);
    }
    let a = Alarm { at: p.now_us() + us, func, arg, gp: p.gp(), gen: 1 };
    let id = p.new_obj(Obj::Alarm(a));
    p.schedule_us(us + 30, Ev::Alarm(id, 1));
    p.ret(id);
}
fn alarm_cancel(p: &mut Psp) {
    let id = p.a(0);
    if matches!(p.objs.get(&id), Some(Obj::Alarm(_))) {
        p.objs.remove(&id);
        p.intr_queue.retain(|c| !matches!(c.done, IntrDone::Alarm(i) if i == id));
        p.ret(0);
    } else {
        p.ret(err::UNKNOWN_ALMID);
    }
}
fn alarm_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let Some(Obj::Alarm(a)) = p.objs.get(&id) else { return p.ret(err::UNKNOWN_ALMID) };
    if !p.mem.valid(at) {
        return p.ret(err::ILLEGAL_ADDR);
    }
    let r = Rec::new(20).d(a.at).u(a.func).u(a.arg);
    put_struct(p, at, &r.0);
    p.ret(0);
}

// --- Minuteurs ---

fn vt(p: &mut Psp, id: u32) -> Option<&mut VTimer> {
    match p.objs.get_mut(&id) {
        Some(Obj::VTimer(v)) => Some(v),
        _ => None,
    }
}
fn vt_create(p: &mut Psp) {
    let Some(name) = p.mem.cstr(p.a(0)).filter(|_| p.a(0) != 0) else { return p.ret(err::ERROR) };
    let v = VTimer { name: cut(name), active: false, base: 0, cur: 0, sched: 0, func: 0, arg: 0, gp: 0, gen: 0 };
    let id = p.new_obj(Obj::VTimer(v));
    p.ret(id);
}
fn vt_delete(p: &mut Psp) {
    let id = p.a(0);
    if vt(p, id).is_none() {
        return p.ret(err::UNKNOWN_VTID);
    }
    p.objs.remove(&id);
    p.ret(0);
}
fn vt_start(p: &mut Psp) {
    let id = p.a(0);
    if id == 0 {
        return p.ret(err::ILLEGAL_VTID);
    }
    let now = p.now_us();
    let Some(v) = vt(p, id) else { return p.ret(err::UNKNOWN_VTID) };
    if v.active {
        return p.ret(1);
    }
    v.active = true;
    v.base = now;
    p.ret(0);
    p.vt_schedule(id);
}
fn vt_stop(p: &mut Psp) {
    let id = p.a(0);
    if id == 0 {
        return p.ret(err::ILLEGAL_VTID);
    }
    let now = p.now_us();
    let Some(v) = vt(p, id) else { return p.ret(err::UNKNOWN_VTID) };
    if !v.active {
        return p.ret(0);
    }
    v.cur += now - v.base;
    v.active = false;
    v.base = 0;
    v.gen += 1;
    p.ret(1);
}
fn vt_time(p: &mut Psp, base: bool, wide: bool) {
    let (id, at) = (p.a(0), p.a(1));
    let t = match p.objs.get(&id) {
        Some(Obj::VTimer(v)) => Some(if base { v.base } else { p.vt_now(v) }),
        _ => None,
    };
    match (t, wide) {
        (Some(t), true) => p.ret64(t),
        (Some(t), false) => {
            p.mem.w64(at, t);
            p.ret(0);
        }
        (None, true) => p.ret64(u64::MAX),
        (None, false) => p.ret(err::UNKNOWN_VTID),
    }
}
fn vt_set_time(p: &mut Psp, wide: bool) {
    let id = p.a(0);
    let t = if wide { p.a64(2) } else { p.mem.r64(p.a(1)) };
    let now = p.now_us();
    let Some(v) = vt(p, id) else {
        return if wide { p.ret64(u64::MAX) } else { p.ret(err::UNKNOWN_VTID) };
    };
    let old = if v.active { v.cur + (now - v.base) } else { v.cur };
    v.cur = t.wrapping_sub(if v.active { now - v.base } else { 0 });
    if wide {
        p.ret64(old);
    } else {
        let at = p.a(1);
        p.mem.w64(at, old);
        p.ret(0);
    }
    p.vt_schedule(id);
}
fn vt_handler(p: &mut Psp, wide: bool) {
    let id = p.a(0);
    let (t, func, arg) = if wide { (p.a64(2), p.a(4), p.a(5)) } else { (if p.a(1) != 0 { p.mem.r64(p.a(1)) } else { 0 }, p.a(2), p.a(3)) };
    let gp = p.gp();
    if id == 0 {
        return p.ret(err::ILLEGAL_VTID);
    }
    let Some(v) = vt(p, id) else { return p.ret(err::UNKNOWN_VTID) };
    v.sched = t;
    v.func = func;
    v.gp = gp;
    if func != 0 {
        v.arg = arg;
    }
    p.ret(0);
    p.vt_schedule(id);
}
fn vt_cancel(p: &mut Psp) {
    let id = p.a(0);
    if id == 0 {
        return p.ret(err::ILLEGAL_VTID);
    }
    let Some(v) = vt(p, id) else { return p.ret(err::UNKNOWN_VTID) };
    v.func = 0;
    v.gen += 1;
    p.ret(0);
}
fn vt_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let Some(Obj::VTimer(v)) = p.objs.get(&id) else { return p.ret(err::UNKNOWN_VTID) };
    let r = Rec::new(72).name(&v.name).u(v.active as u32).d(v.base).d(p.vt_now(v)).d(v.sched).u(v.func).u(v.arg);
    put_struct(p, at, &r.0);
    p.ret(0);
}

// --- Rappels ---

fn cb_create(p: &mut Psp) {
    let Some(name) = p.mem.cstr(p.a(0)).filter(|_| p.a(0) != 0) else { return p.ret(err::ERROR) };
    let (func, common) = (p.a(1), p.a(2));
    if func & 0xF000_0000 != 0 {
        return p.ret(err::ILLEGAL_ADDR);
    }
    let c = Callback { name: cut(name), thread: p.cur, func, common, count: 0, arg: 0, gp: p.gp() };
    let id = p.new_obj(Obj::Callback(c));
    p.ret(id);
}
fn cb_delete(p: &mut Psp) {
    let id = p.a(0);
    if p.callback(id).is_none() {
        return p.ret(err::UNKNOWN_CBID);
    }
    p.objs.remove(&id);
    p.ret(0);
}
fn cb_notify(p: &mut Psp) {
    let (id, arg) = (p.a(0), p.a(1));
    if p.callback(id).is_none() {
        return p.ret(err::UNKNOWN_CBID);
    }
    p.ret(0);
    p.notify_callback(id, arg);
}
fn cb_cancel(p: &mut Psp) {
    let id = p.a(0);
    let Some(c) = p.callback_mut(id) else { return p.ret(err::UNKNOWN_CBID) };
    c.count = 0;
    c.arg = 0;
    p.ret(0);
}
fn cb_count(p: &mut Psp) {
    let id = p.a(0);
    let v = p.callback(id).map(|c| c.count).unwrap_or(err::UNKNOWN_CBID);
    p.ret(v);
}
fn cb_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let Some(c) = p.callback(id) else { return p.ret(err::UNKNOWN_CBID) };
    let r = Rec::new(56).name(&c.name).u(c.thread).u(c.func).u(c.common).u(c.count).u(c.arg);
    put_struct(p, at, &r.0);
    p.ret(0);
}

fn eh_register(p: &mut Psp) {
    let Some(name) = p.mem.cstr(p.a(0)).filter(|_| p.a(0) != 0) else { return p.ret(err::ERROR) };
    let (thread, mask, func, common) = (p.a(1), p.a(2), p.a(3), p.a(4));
    if thread == 0 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    if mask & !15 != 0 {
        return p.ret(0x8002_0196);
    }
    if thread != 0xFFFF_FFF0 && p.thread(thread).is_none() && thread != 0xFFFF_FFFF {
        return p.ret(err::UNKNOWN_THID);
    }
    let id = p.new_obj(Obj::EventHandler(EventHandler { name: cut(name), thread, mask, func, common }));
    p.ret(id);
}
fn eh_release(p: &mut Psp) {
    let id = p.a(0);
    if matches!(p.objs.get(&id), Some(Obj::EventHandler(_))) {
        p.objs.remove(&id);
        p.ret(0);
    } else {
        p.ret(err::UNKNOWN_TEID);
    }
}
fn eh_refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let Some(Obj::EventHandler(h)) = p.objs.get(&id) else { return p.ret(err::UNKNOWN_TEID) };
    let r = Rec::new(52).name(&h.name).u(h.thread).u(h.mask).u(h.func).u(h.common);
    put_struct(p, at, &r.0);
    p.ret(0);
}

pub const TABLE: &[(&str, F)] = &[
    ("sceKernelCreateSema", sema_create),
    ("sceKernelDeleteSema", sema_delete),
    ("sceKernelSignalSema", sema_signal),
    ("sceKernelWaitSema", |p| sema_wait(p, false)),
    ("sceKernelWaitSemaCB", |p| sema_wait(p, true)),
    ("sceKernelPollSema", sema_poll),
    ("sceKernelCancelSema", sema_cancel),
    ("sceKernelReferSemaStatus", sema_refer),
    ("sceKernelCreateEventFlag", evf_create),
    ("sceKernelDeleteEventFlag", evf_delete),
    ("sceKernelSetEventFlag", evf_set),
    ("sceKernelClearEventFlag", evf_clear),
    ("sceKernelWaitEventFlag", |p| evf_wait(p, false)),
    ("sceKernelWaitEventFlagCB", |p| evf_wait(p, true)),
    ("sceKernelPollEventFlag", evf_poll),
    ("sceKernelCancelEventFlag", evf_cancel),
    ("sceKernelReferEventFlagStatus", evf_refer),
    ("sceKernelCreateMutex", mutex_create),
    ("sceKernelDeleteMutex", mutex_delete),
    ("sceKernelLockMutex", |p| mutex_lock(p, false)),
    ("sceKernelLockMutexCB", |p| mutex_lock(p, true)),
    ("sceKernelTryLockMutex", mutex_trylock),
    ("sceKernelUnlockMutex", mutex_unlock),
    ("sceKernelCancelMutex", mutex_cancel),
    ("sceKernelReferMutexStatus", mutex_refer),
    ("sceKernelCreateLwMutex", lw_create),
    ("sceKernelDeleteLwMutex", lw_delete),
    ("sceKernelLockLwMutex", |p| lw_lock(p, false)),
    ("sceKernelLockLwMutexCB", |p| lw_lock(p, true)),
    ("sceKernelTryLockLwMutex", |p| lw_trylock(p, err::MUTEX_LOCKED)),
    ("sceKernelTryLockLwMutex_600", |p| lw_trylock(p, err::LWMUTEX_LOCKED)),
    ("sceKernelUnlockLwMutex", lw_unlock),
    ("sceKernelReferLwMutexStatus", |p| lw_refer(p, true)),
    ("sceKernelReferLwMutexStatusByID", |p| lw_refer(p, false)),
    ("sceKernelCreateMbx", mbx_create),
    ("sceKernelDeleteMbx", mbx_delete),
    ("sceKernelSendMbx", mbx_send),
    ("sceKernelReceiveMbx", |p| mbx_recv(p, false, false)),
    ("sceKernelReceiveMbxCB", |p| mbx_recv(p, false, true)),
    ("sceKernelPollMbx", |p| mbx_recv(p, true, false)),
    ("sceKernelCancelReceiveMbx", mbx_cancel),
    ("sceKernelReferMbxStatus", mbx_refer),
    ("sceKernelCreateMsgPipe", pipe_create),
    ("sceKernelDeleteMsgPipe", pipe_delete),
    ("sceKernelSendMsgPipe", |p| pipe_op(p, true, false, false)),
    ("sceKernelSendMsgPipeCB", |p| pipe_op(p, true, false, true)),
    ("sceKernelTrySendMsgPipe", |p| pipe_op(p, true, true, false)),
    ("sceKernelReceiveMsgPipe", |p| pipe_op(p, false, false, false)),
    ("sceKernelReceiveMsgPipeCB", |p| pipe_op(p, false, false, true)),
    ("sceKernelTryReceiveMsgPipe", |p| pipe_op(p, false, true, false)),
    ("sceKernelCancelMsgPipe", pipe_cancel),
    ("sceKernelReferMsgPipeStatus", pipe_refer),
    ("sceKernelCreateFpl", fpl_create),
    ("sceKernelDeleteFpl", fpl_delete),
    ("sceKernelAllocateFpl", |p| fpl_alloc(p, false, false)),
    ("sceKernelAllocateFplCB", |p| fpl_alloc(p, false, true)),
    ("sceKernelTryAllocateFpl", |p| fpl_alloc(p, true, false)),
    ("sceKernelFreeFpl", fpl_free),
    ("sceKernelCancelFpl", fpl_cancel),
    ("sceKernelReferFplStatus", fpl_refer),
    ("sceKernelCreateVpl", vpl_create),
    ("sceKernelDeleteVpl", vpl_delete),
    ("sceKernelAllocateVpl", |p| vpl_allocate(p, false, false)),
    ("sceKernelAllocateVplCB", |p| vpl_allocate(p, false, true)),
    ("sceKernelTryAllocateVpl", |p| vpl_allocate(p, true, false)),
    ("sceKernelFreeVpl", vpl_free),
    ("sceKernelCancelVpl", vpl_cancel),
    ("sceKernelReferVplStatus", vpl_refer),
    ("sceKernelCreateTlspl", tls_create),
    ("sceKernelDeleteTlspl", tls_delete),
    ("sceKernelGetTlsAddr", tls_get),
    ("0xFA835CDE sceKernelGetTlsAddr", tls_get),
    ("0x65F54FFB _sceKernelAllocateTlspl", tls_alloc),
    ("sceKernelFreeTlspl", tls_free),
    ("sceKernelReferTlsplStatus", tls_refer),
    ("sceKernelSetAlarm", |p| alarm_set(p, p.a(0) as u64, p.a(1), p.a(2))),
    ("sceKernelSetSysClockAlarm", |p| {
        if !p.mem.valid(p.a(0)) {
            return p.ret(err::ILLEGAL_ADDR);
        }
        alarm_set(p, p.mem.r64(p.a(0)), p.a(1), p.a(2))
    }),
    ("sceKernelCancelAlarm", alarm_cancel),
    ("sceKernelReferAlarmStatus", alarm_refer),
    ("sceKernelCreateVTimer", vt_create),
    ("sceKernelDeleteVTimer", vt_delete),
    ("sceKernelStartVTimer", vt_start),
    ("sceKernelStopVTimer", vt_stop),
    ("sceKernelGetVTimerTime", |p| vt_time(p, false, false)),
    ("sceKernelGetVTimerTimeWide", |p| vt_time(p, false, true)),
    ("sceKernelGetVTimerBase", |p| vt_time(p, true, false)),
    ("sceKernelGetVTimerBaseWide", |p| vt_time(p, true, true)),
    ("sceKernelSetVTimerTime", |p| vt_set_time(p, false)),
    ("sceKernelSetVTimerTimeWide", |p| vt_set_time(p, true)),
    ("sceKernelSetVTimerHandler", |p| vt_handler(p, false)),
    ("sceKernelSetVTimerHandlerWide", |p| vt_handler(p, true)),
    ("sceKernelCancelVTimerHandler", vt_cancel),
    ("sceKernelReferVTimerStatus", vt_refer),
    ("sceKernelCreateCallback", cb_create),
    ("sceKernelDeleteCallback", cb_delete),
    ("sceKernelNotifyCallback", cb_notify),
    ("sceKernelCancelCallback", cb_cancel),
    ("sceKernelGetCallbackCount", cb_count),
    ("sceKernelReferCallbackStatus", cb_refer),
    ("sceKernelRegisterThreadEventHandler", eh_register),
    ("sceKernelReleaseThreadEventHandler", eh_release),
    ("sceKernelReferThreadEventHandlerStatus", eh_refer),
];
