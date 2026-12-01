//! Objets de synchronisation : sémaphores, drapeaux, mutex (et légers), conditions, verrous lecteurs/rédacteur,
//! tubes, rappels, minuteries, signaux.
use super::thread::{State, Wait};
use super::{err, Obj, F};
use crate::vita::{Ev, Vita, MHZ};
use std::collections::VecDeque;

pub struct Sema {
    pub name: String,
    pub attr: u32,
    pub init: i32,
    pub count: i32,
    pub max: i32,
}
pub struct Evf {
    pub name: String,
    pub attr: u32,
    pub init: u32,
    pub bits: u32,
}
pub struct Mutex {
    pub name: String,
    pub attr: u32,
    pub init: i32,
    pub count: i32,
    pub owner: u32,
    /// Mutex léger : adresse de sa structure.
    pub work: u32,
}
pub struct Cond {
    pub name: String,
    pub attr: u32,
    pub mutex: u32,
    pub lw: bool,
}
pub struct Rw {
    pub name: String,
    pub attr: u32,
    pub readers: i32,
    pub writer: u32,
}
pub struct Pipe {
    pub name: String,
    pub attr: u32,
    pub size: usize,
    pub data: VecDeque<u8>,
}
pub struct Callback {
    pub name: String,
    pub thread: u32,
    pub func: u32,
    pub common: u32,
    pub notifier: u32,
    pub count: u32,
    pub arg: u32,
}
pub struct Timer {
    pub name: String,
    pub attr: u32,
    pub base: u64,
    pub running: bool,
    pub value: u64,
    pub interval: u64,
    pub repeat: bool,
    pub pulse: bool,
    pub event: bool,
    pub gen: u64,
}

macro_rules! get {
    ($v:expr, $id:expr, $k:ident, $e:expr) => {
        match $v.objs.get_mut(&$id) {
            Some(Obj::$k(x)) => x,
            _ => return $e,
        }
    };
}

fn info_head(v: &Vita, p: u32, id: u32, name: &str, rest: &[u32]) {
    let n = name.as_bytes();
    let n = &n[..n.len().min(31)];
    v.mem.w32(p + 4, id);
    v.mem.slice_mut(p + 8, 32).fill(0);
    v.mem.slice_mut(p + 8, n.len() as u32).copy_from_slice(n);
    for (i, w) in rest.iter().enumerate() {
        v.mem.w32(p + 0x28 + 4 * i as u32, *w);
    }
}

/// Réveille tout le monde (objet supprimé ou attente annulée) ; rend le nombre de fils.
fn cancel(v: &mut Vita, ret: u32, f: impl Fn(Wait) -> bool) -> u32 {
    let l = v.waiters(f);
    for &t in &l {
        v.wake(t, ret);
    }
    l.len() as u32
}

// --- Sémaphores ---

fn sema_create(v: &mut Vita) -> u32 {
    let (name, attr, init, max) = (v.mem.cstr(v.a(0)), v.a(1), v.a(2) as i32, v.a(3) as i32);
    if max <= 0 || init < 0 || init > max {
        return err::ILLEGAL_COUNT;
    }
    v.add(Obj::Sema(Sema { name, attr, init, count: init, max }))
}
fn sema_delete(v: &mut Vita) -> u32 {
    let id = v.a(0);
    get!(v, id, Sema, err::UNKNOWN_SEMA);
    cancel(v, err::WAIT_DELETE, |w| matches!(w, Wait::Sema(i, _) if i == id));
    v.objs.remove(&id);
    0
}
fn sema_wait_(v: &mut Vita, cb: bool) -> u32 {
    if cb && v.run_callback() {
        return 0;
    }
    let (id, n, to) = (v.a(0), v.a(1) as i32, v.a(2));
    let s = get!(v, id, Sema, err::UNKNOWN_SEMA);
    if n <= 0 || n > s.max {
        return err::ILLEGAL_COUNT;
    }
    if s.count >= n {
        s.count -= n;
        return 0;
    }
    v.wait(Wait::Sema(id, n), to, cb)
}
fn sema_wait(v: &mut Vita) -> u32 {
    sema_wait_(v, false)
}
fn sema_wait_cb(v: &mut Vita) -> u32 {
    sema_wait_(v, true)
}
fn sema_poll(v: &mut Vita) -> u32 {
    let (id, n) = (v.a(0), v.a(1) as i32);
    let s = get!(v, id, Sema, err::UNKNOWN_SEMA);
    if n <= 0 || n > s.max {
        return err::ILLEGAL_COUNT;
    }
    if s.count < n {
        return err::SEMA_ZERO;
    }
    s.count -= n;
    0
}
fn sema_signal(v: &mut Vita) -> u32 {
    let (id, n) = (v.a(0), v.a(1) as i32);
    let s = get!(v, id, Sema, err::UNKNOWN_SEMA);
    if n < 0 {
        return err::ILLEGAL_COUNT;
    }
    let attr = s.attr;
    let (mut count, max) = (s.count as i64 + n as i64, s.max as i64);
    let mut list = Vec::new();
    for t in v.waiters_attr(attr, |w| matches!(w, Wait::Sema(i, _) if i == id)) {
        if let Some(Wait::Sema(_, k)) = v.thread(t).map(|t| t.wait) {
            // Le premier qui ne peut pas passer bloque les suivants.
            if count < k as i64 {
                break;
            }
            count -= k as i64;
            list.push(t);
        }
    }
    if count > max {
        return err::SEMA_OVF;
    }
    get!(v, id, Sema, 0).count = count as i32;
    for t in list {
        v.wake(t, 0);
    }
    0
}
fn sema_cancel(v: &mut Vita) -> u32 {
    let (id, n, p) = (v.a(0), v.a(1) as i32, v.a(2));
    let s = get!(v, id, Sema, err::UNKNOWN_SEMA);
    if n > s.max {
        return err::ILLEGAL_COUNT;
    }
    s.count = if n < 0 { s.init } else { n };
    let k = cancel(v, err::WAIT_CANCEL, |w| matches!(w, Wait::Sema(i, _) if i == id));
    if p != 0 {
        v.mem.w32(p, k);
    }
    0
}
fn sema_info(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    let n = v.waiters(|w| matches!(w, Wait::Sema(i, _) if i == id)).len() as u32;
    let s = get!(v, id, Sema, err::UNKNOWN_SEMA);
    let (name, r) = (s.name.clone(), [s.attr, s.init as u32, s.count as u32, s.max as u32, n]);
    info_head(v, p, id, &name, &r);
    0
}

// --- Drapeaux ---

fn evf_ok(bits: u32, pat: u32, mode: u32) -> bool {
    if mode & 1 != 0 { bits & pat != 0 } else { bits & pat == pat }
}
fn evf_clear(bits: u32, pat: u32, mode: u32) -> u32 {
    if mode & 2 != 0 {
        0
    } else if mode & 4 != 0 {
        bits & !pat
    } else {
        bits
    }
}
fn evf_create(v: &mut Vita) -> u32 {
    let (name, attr, bits) = (v.mem.cstr(v.a(0)), v.a(1), v.a(2));
    v.add(Obj::Evf(Evf { name, attr, init: bits, bits }))
}
fn evf_delete(v: &mut Vita) -> u32 {
    let id = v.a(0);
    get!(v, id, Evf, err::UNKNOWN_EVF);
    cancel(v, err::WAIT_DELETE, |w| matches!(w, Wait::Evf(i, ..) if i == id));
    v.objs.remove(&id);
    0
}
fn evf_set(v: &mut Vita) -> u32 {
    let (id, b) = (v.a(0), v.a(1));
    let e = get!(v, id, Evf, err::UNKNOWN_EVF);
    e.bits |= b;
    let attr = e.attr;
    for t in v.waiters_attr(attr, |w| matches!(w, Wait::Evf(i, ..) if i == id)) {
        if let Some(Wait::Evf(_, pat, mode, out)) = v.thread(t).map(|t| t.wait) {
            let e = get!(v, id, Evf, 0);
            if evf_ok(e.bits, pat, mode) {
                let b = e.bits;
                e.bits = evf_clear(b, pat, mode);
                if out != 0 {
                    v.mem.w32(out, b);
                }
                v.wake(t, 0);
            }
        }
    }
    0
}
fn evf_clear_bits(v: &mut Vita) -> u32 {
    let (id, b) = (v.a(0), v.a(1));
    get!(v, id, Evf, err::UNKNOWN_EVF).bits &= b;
    0
}
fn evf_try(v: &mut Vita) -> Result<(), u32> {
    let (id, pat, mode, out) = (v.a(0), v.a(1), v.a(2), v.a(3));
    let Some(Obj::Evf(e)) = v.objs.get_mut(&id) else { return Err(err::UNKNOWN_EVF) };
    if pat == 0 {
        return Err(err::ILLEGAL_PATTERN);
    }
    let b = e.bits;
    let ok = evf_ok(b, pat, mode);
    if ok {
        e.bits = evf_clear(b, pat, mode);
    }
    if out != 0 {
        v.mem.w32(out, b);
    }
    if ok { Ok(()) } else { Err(0) }
}
fn evf_wait_(v: &mut Vita, cb: bool) -> u32 {
    if cb && v.run_callback() {
        return 0;
    }
    match evf_try(v) {
        Ok(()) => 0,
        Err(0) => {
            let (id, pat, mode, out, to) = (v.a(0), v.a(1), v.a(2), v.a(3), v.a(4));
            let single = get!(v, id, Evf, 0).attr & 0x1000 == 0;
            if single && !v.waiters(|w| matches!(w, Wait::Evf(i, ..) if i == id)).is_empty() {
                return err::EVF_MULTI;
            }
            v.wait(Wait::Evf(id, pat, mode, out), to, cb)
        }
        Err(e) => e,
    }
}
fn evf_wait(v: &mut Vita) -> u32 {
    evf_wait_(v, false)
}
fn evf_wait_cb(v: &mut Vita) -> u32 {
    evf_wait_(v, true)
}
fn evf_poll(v: &mut Vita) -> u32 {
    match evf_try(v) {
        Ok(()) => 0,
        Err(0) => err::EVF_COND,
        Err(e) => e,
    }
}
fn evf_cancel(v: &mut Vita) -> u32 {
    let (id, b, p) = (v.a(0), v.a(1), v.a(2));
    get!(v, id, Evf, err::UNKNOWN_EVF).bits = b;
    let n = cancel(v, err::WAIT_CANCEL, |w| matches!(w, Wait::Evf(i, ..) if i == id));
    if p != 0 {
        v.mem.w32(p, n);
    }
    0
}
fn evf_info(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    let n = v.waiters(|w| matches!(w, Wait::Evf(i, ..) if i == id)).len() as u32;
    let e = get!(v, id, Evf, err::UNKNOWN_EVF);
    let (name, r) = (e.name.clone(), [e.attr, e.init, e.bits, n]);
    info_head(v, p, id, &name, &r);
    0
}

// --- Mutex ---

impl Vita {
    /// Prend un mutex pour `t` ; Err(0) : occupé.
    fn mutex_take(&mut self, id: u32, t: u32, n: i32) -> Result<(), u32> {
        let Some(Obj::Mutex(m)) = self.objs.get_mut(&id) else { return Err(err::UNKNOWN_MUTEX) };
        let lw = if m.work != 0 { err::LW } else { 0 };
        if n <= 0 {
            return Err(err::ILLEGAL_COUNT);
        }
        if m.count == 0 {
            if n > 1 && m.attr & 2 == 0 {
                return Err(err::ILLEGAL_COUNT);
            }
            m.count = n;
            m.owner = t;
            return Ok(());
        }
        if m.owner == t {
            if m.attr & 2 == 0 {
                return Err(err::MUTEX_RECURSIVE + lw);
            }
            m.count = match m.count.checked_add(n) {
                Some(c) => c,
                None => return Err(err::MUTEX_OVF + lw),
            };
            return Ok(());
        }
        Err(0)
    }
    /// Mutex libre : donné au premier fil qui l'attend.
    fn mutex_next(&mut self, id: u32) {
        let Some(Obj::Mutex(m)) = self.objs.get(&id) else { return };
        let attr = m.attr;
        if m.count != 0 {
            return;
        }
        if let Some(&t) = self.waiters_attr(attr, |w| matches!(w, Wait::Mutex(i, _) if i == id)).first() {
            let n = match self.thread(t).map(|t| t.wait) {
                Some(Wait::Mutex(_, n)) => n,
                _ => 1,
            };
            if let Some(Obj::Mutex(m)) = self.objs.get_mut(&id) {
                m.owner = t;
                m.count = n;
            }
            let r = self.thread_mut(t).map_or(0, |t| std::mem::take(&mut t.pending));
            self.wake(t, r);
        }
    }
    fn mutex_release(&mut self, id: u32, t: u32, n: i32) -> u32 {
        let Some(Obj::Mutex(m)) = self.objs.get_mut(&id) else { return err::UNKNOWN_MUTEX };
        let lw = if m.work != 0 { err::LW } else { 0 };
        if n <= 0 {
            return err::ILLEGAL_COUNT;
        }
        if m.count == 0 || m.owner != t {
            return err::MUTEX_NOT_OWNED + lw;
        }
        if n > m.count {
            return err::MUTEX_UDF + lw;
        }
        m.count -= n;
        if m.count == 0 {
            m.owner = 0;
            self.mutex_next(id);
        }
        0
    }
    /// Fin d'attente d'une condition : le mutex est repris avant le retour, avec la valeur rendue.
    fn cond_wake(&mut self, t: u32, c: u32, n: i32, ret: u32) {
        let Some(Obj::Cond(x)) = self.objs.get(&c) else { return self.wake(t, ret) };
        let m = x.mutex;
        match self.mutex_take(m, t, n) {
            Ok(()) => self.wake(t, ret),
            Err(_) => {
                // Attend le mutex ; un délai dépassé est perdu une fois le mutex rendu.
                if let Some(x) = self.thread_mut(t) {
                    x.wait = Wait::Mutex(m, n);
                    x.wait_seq = 0;
                    x.timeout_ptr = 0;
                    x.pending = ret;
                }
                let seq = self.ready_seq;
                self.ready_seq += 1;
                if let Some(x) = self.thread_mut(t) {
                    x.wait_seq = seq;
                }
            }
        }
    }
    pub fn cond_timeout(&mut self, t: u32, c: u32) {
        let n = self.cond_count(t);
        // Le mutex est repris même après un délai dépassé.
        let Some(Obj::Cond(x)) = self.objs.get(&c) else { return self.wake(t, err::WAIT_TIMEOUT) };
        let m = x.mutex;
        match self.mutex_take(m, t, n) {
            Ok(()) => self.wake(t, err::WAIT_TIMEOUT),
            Err(_) => self.cond_wake(t, c, n, err::WAIT_TIMEOUT),
        }
    }
    fn cond_count(&self, _t: u32) -> i32 {
        1
    }
    pub fn delete_callback(&mut self, id: u32) {
        if let Some(Obj::Callback(c)) = self.objs.remove(&id) {
            if let Some(t) = self.thread_mut(c.thread) {
                t.callbacks.retain(|&x| x != id);
            }
            self.k.display.callbacks.retain(|&x| x != id);
        }
    }
    /// Signale un rappel.
    pub fn notify(&mut self, id: u32, from: u32, arg: u32) -> u32 {
        let Some(Obj::Callback(c)) = self.objs.get_mut(&id) else { return err::UNKNOWN_CB };
        c.count += 1;
        c.arg = arg;
        c.notifier = from;
        let t = c.thread;
        self.callback_ready(t);
        0
    }
    pub fn timer_event(&mut self, id: u32, gen: u64) {
        let Some(Obj::Timer(t)) = self.objs.get_mut(&id) else { return };
        if t.gen != gen || !t.running {
            return;
        }
        let (pulse, rep, iv) = (t.pulse, t.repeat, t.interval);
        t.event = !pulse;
        if rep && iv != 0 {
            self.schedule(iv * MHZ, Ev::Timer(id, gen));
        }
        for w in self.waiters(|w| matches!(w, Wait::Timer(i, _) if i == id)) {
            self.wake(w, 0);
        }
    }
}

fn mutex_create(v: &mut Vita) -> u32 {
    let (name, attr, init) = (v.mem.cstr(v.a(0)), v.a(1), v.a(2) as i32);
    if init < 0 || (init > 1 && attr & 2 == 0) {
        return err::ILLEGAL_COUNT;
    }
    let owner = if init > 0 { v.cur } else { 0 };
    v.add(Obj::Mutex(Mutex { name, attr, init, count: init, owner, work: 0 }))
}
fn mutex_drop(v: &mut Vita, id: u32) -> u32 {
    get!(v, id, Mutex, err::UNKNOWN_MUTEX);
    cancel(v, err::WAIT_DELETE, |w| matches!(w, Wait::Mutex(i, _) if i == id));
    v.objs.remove(&id);
    0
}
fn mutex_delete(v: &mut Vita) -> u32 {
    let id = v.a(0);
    mutex_drop(v, id)
}
fn mutex_lock_(v: &mut Vita, id: u32, n: i32, to: u32, cb: bool) -> u32 {
    let t = v.cur;
    match v.mutex_take(id, t, n) {
        Ok(()) => 0,
        Err(0) => v.wait(Wait::Mutex(id, n), to, cb),
        Err(e) => e,
    }
}
fn mutex_lock(v: &mut Vita) -> u32 {
    let (id, n, to) = (v.a(0), v.a(1) as i32, v.a(2));
    mutex_lock_(v, id, n, to, false)
}
fn mutex_lock_cb(v: &mut Vita) -> u32 {
    if v.run_callback() {
        return 0;
    }
    let (id, n, to) = (v.a(0), v.a(1) as i32, v.a(2));
    mutex_lock_(v, id, n, to, true)
}
fn mutex_try(v: &mut Vita) -> u32 {
    let (id, n, t) = (v.a(0), v.a(1) as i32, v.cur);
    match v.mutex_take(id, t, n) {
        Ok(()) => 0,
        Err(0) => err::MUTEX_OWN,
        Err(e) => e,
    }
}
fn mutex_unlock(v: &mut Vita) -> u32 {
    let (id, n, t) = (v.a(0), v.a(1) as i32, v.cur);
    v.mutex_release(id, t, n)
}
fn mutex_cancel(v: &mut Vita) -> u32 {
    let (id, n, p) = (v.a(0), v.a(1) as i32, v.a(2));
    let m = get!(v, id, Mutex, err::UNKNOWN_MUTEX);
    m.count = if n < 0 { m.init } else { n };
    m.owner = 0;
    let k = cancel(v, err::WAIT_CANCEL, |w| matches!(w, Wait::Mutex(i, _) if i == id));
    if p != 0 {
        v.mem.w32(p, k);
    }
    0
}
fn mutex_info(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    let n = v.waiters(|w| matches!(w, Wait::Mutex(i, _) if i == id)).len() as u32;
    let m = get!(v, id, Mutex, err::UNKNOWN_MUTEX);
    let (name, r) = (m.name.clone(), [m.attr, m.init as u32, m.count as u32, m.owner, n]);
    info_head(v, p, id, &name, &r);
    0
}

// --- Mutex et conditions légers (état tenu par le noyau, désigné par l'adresse de la structure) ---

fn lw_create(v: &mut Vita) -> u32 {
    let (work, name, attr, init) = (v.a(0), v.mem.cstr(v.a(1)), v.a(2), v.a(3) as i32);
    if init < 0 || (init > 1 && attr & 2 == 0) {
        return err::ILLEGAL_COUNT;
    }
    let owner = if init > 0 { v.cur } else { 0 };
    let id = v.add(Obj::Mutex(Mutex { name, attr, init, count: init, owner, work }));
    v.k.lw.insert(work, id);
    v.mem.slice_mut(work, 32).fill(0);
    v.mem.w32(work + 16, id);
    0
}
const UNKNOWN_LW: u32 = err::UNKNOWN_MUTEX + err::LW;
fn lw_id(v: &Vita, work: u32) -> u32 {
    v.k.lw.get(&work).copied().unwrap_or(0)
}
fn lw_delete(v: &mut Vita) -> u32 {
    let w = v.a(0);
    let Some(id) = v.k.lw.remove(&w) else { return UNKNOWN_LW };
    mutex_drop(v, id)
}
fn lw_lock_(v: &mut Vita, cb: bool) -> u32 {
    if cb && v.run_callback() {
        return 0;
    }
    let (id, n, to) = (lw_id(v, v.a(0)), v.a(1) as i32, v.a(2));
    if id == 0 {
        return UNKNOWN_LW;
    }
    mutex_lock_(v, id, n, to, cb)
}
fn lw_lock(v: &mut Vita) -> u32 {
    lw_lock_(v, false)
}
fn lw_lock_cb(v: &mut Vita) -> u32 {
    lw_lock_(v, true)
}
fn lw_try(v: &mut Vita) -> u32 {
    let (id, n, t) = (lw_id(v, v.a(0)), v.a(1) as i32, v.cur);
    match v.mutex_take(id, t, n) {
        Ok(()) => 0,
        Err(0) => err::MUTEX_OWN + err::LW,
        Err(err::UNKNOWN_MUTEX) => UNKNOWN_LW,
        Err(e) => e,
    }
}
fn lw_unlock(v: &mut Vita) -> u32 {
    let (id, n, t) = (lw_id(v, v.a(0)), v.a(1) as i32, v.cur);
    match v.mutex_release(id, t, n) {
        err::UNKNOWN_MUTEX => UNKNOWN_LW,
        e => e,
    }
}
fn lw_info(v: &mut Vita) -> u32 {
    let (w, p) = (v.a(0), v.a(1));
    let id = lw_id(v, w);
    let m = get!(v, id, Mutex, UNKNOWN_LW);
    let (name, r) = (m.name.clone(), [m.attr, w, m.init as u32, m.count as u32, m.owner, 0]);
    info_head(v, p, id, &name, &r);
    0
}

fn cond_create(v: &mut Vita) -> u32 {
    let (name, attr, mutex) = (v.mem.cstr(v.a(0)), v.a(1), v.a(2));
    get!(v, mutex, Mutex, err::UNKNOWN_MUTEX);
    v.add(Obj::Cond(Cond { name, attr, mutex, lw: false }))
}
fn cond_drop(v: &mut Vita, id: u32) -> u32 {
    get!(v, id, Cond, err::UNKNOWN_COND);
    cancel(v, err::WAIT_DELETE, |w| matches!(w, Wait::Cond(i) if i == id));
    v.objs.remove(&id);
    0
}
fn cond_delete(v: &mut Vita) -> u32 {
    let id = v.a(0);
    cond_drop(v, id)
}
fn cond_wait_(v: &mut Vita, id: u32, to: u32, cb: bool) -> u32 {
    let c = get!(v, id, Cond, err::UNKNOWN_COND);
    let (m, t) = (c.mutex, v.cur);
    let r = v.mutex_release(m, t, 1);
    if r != 0 {
        return r;
    }
    v.wait(Wait::Cond(id), to, cb)
}
fn cond_wait(v: &mut Vita) -> u32 {
    let (id, to) = (v.a(0), v.a(1));
    cond_wait_(v, id, to, false)
}
fn cond_wait_cb(v: &mut Vita) -> u32 {
    if v.run_callback() {
        return 0;
    }
    let (id, to) = (v.a(0), v.a(1));
    // Les rappels ne réveillent pas cette attente : le mutex est déjà rendu.
    cond_wait_(v, id, to, false)
}
fn cond_signal_(v: &mut Vita, id: u32, max: usize, to: u32) -> u32 {
    let c = get!(v, id, Cond, err::UNKNOWN_COND);
    let attr = c.attr;
    let l = v.waiters_attr(attr, |w| matches!(w, Wait::Cond(i) if i == id));
    for t in l.into_iter().filter(|&t| to == 0 || t == to).take(max) {
        v.cond_wake(t, id, 1, 0);
    }
    0
}
fn cond_signal(v: &mut Vita) -> u32 {
    let id = v.a(0);
    cond_signal_(v, id, 1, 0)
}
fn cond_all(v: &mut Vita) -> u32 {
    let id = v.a(0);
    cond_signal_(v, id, usize::MAX, 0)
}
fn cond_to(v: &mut Vita) -> u32 {
    let (id, t) = (v.a(0), v.a(1));
    cond_signal_(v, id, 1, t)
}
fn cond_info(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    let n = v.waiters(|w| matches!(w, Wait::Cond(i) if i == id)).len() as u32;
    let c = get!(v, id, Cond, err::UNKNOWN_COND);
    let (name, r) = (c.name.clone(), [c.attr, c.mutex, n]);
    info_head(v, p, id, &name, &r);
    0
}
fn lwc_create(v: &mut Vita) -> u32 {
    let (work, name, attr, mw) = (v.a(0), v.mem.cstr(v.a(1)), v.a(2), v.a(3));
    let m = lw_id(v, mw);
    if m == 0 {
        return UNKNOWN_LW;
    }
    let id = v.add(Obj::Cond(Cond { name, attr, mutex: m, lw: true }));
    v.k.lwcond.insert(work, id);
    v.mem.w32(work, id);
    0
}
fn lwc_id(v: &Vita) -> u32 {
    v.k.lwcond.get(&v.a(0)).copied().unwrap_or(0)
}
fn lwc(r: u32) -> u32 {
    if r == err::UNKNOWN_COND { err::UNKNOWN_LWCOND } else { r }
}
fn lwc_delete(v: &mut Vita) -> u32 {
    let w = v.a(0);
    let id = v.k.lwcond.remove(&w).unwrap_or(0);
    lwc(cond_drop(v, id))
}
fn lwc_wait(v: &mut Vita) -> u32 {
    let (id, to) = (lwc_id(v), v.a(1));
    lwc(cond_wait_(v, id, to, false))
}
fn lwc_signal(v: &mut Vita) -> u32 {
    let id = lwc_id(v);
    lwc(cond_signal_(v, id, 1, 0))
}
fn lwc_all(v: &mut Vita) -> u32 {
    let id = lwc_id(v);
    lwc(cond_signal_(v, id, usize::MAX, 0))
}
fn lwc_to(v: &mut Vita) -> u32 {
    let (id, t) = (lwc_id(v), v.a(1));
    lwc(cond_signal_(v, id, 1, t))
}

// --- Lecteurs et rédacteur ---

fn rw_create(v: &mut Vita) -> u32 {
    let (name, attr) = (v.mem.cstr(v.a(0)), v.a(1));
    v.add(Obj::Rw(Rw { name, attr, readers: 0, writer: 0 }))
}
fn rw_delete(v: &mut Vita) -> u32 {
    let id = v.a(0);
    get!(v, id, Rw, err::UNKNOWN_RW);
    cancel(v, err::WAIT_DELETE, |w| matches!(w, Wait::RwRead(i) | Wait::RwWrite(i) if i == id));
    v.objs.remove(&id);
    0
}
fn rw_lock(v: &mut Vita, write: bool, wait: bool, cb: bool) -> u32 {
    if cb && v.run_callback() {
        return 0;
    }
    let (id, to, t) = (v.a(0), v.a(1), v.cur);
    let r = get!(v, id, Rw, err::UNKNOWN_RW);
    if r.writer == t {
        return err::RW_RECURSIVE;
    }
    if r.writer == 0 && (!write || r.readers == 0) {
        if write {
            r.writer = t;
        } else {
            r.readers += 1;
        }
        return 0;
    }
    if !wait {
        return err::RW_LOCK;
    }
    v.wait(if write { Wait::RwWrite(id) } else { Wait::RwRead(id) }, to, cb)
}
fn rw_next(v: &mut Vita, id: u32) {
    for t in v.waiters(|w| matches!(w, Wait::RwRead(i) | Wait::RwWrite(i) if i == id)) {
        let write = matches!(v.thread(t).map(|t| t.wait), Some(Wait::RwWrite(_)));
        let Some(Obj::Rw(r)) = v.objs.get_mut(&id) else { return };
        if r.writer != 0 || (write && r.readers != 0) {
            return;
        }
        if write {
            r.writer = t;
        } else {
            r.readers += 1;
        }
        v.wake(t, 0);
    }
}
fn rw_rlock(v: &mut Vita) -> u32 {
    rw_lock(v, false, true, false)
}
fn rw_rlock_cb(v: &mut Vita) -> u32 {
    rw_lock(v, false, true, true)
}
fn rw_wlock(v: &mut Vita) -> u32 {
    rw_lock(v, true, true, false)
}
fn rw_wlock_cb(v: &mut Vita) -> u32 {
    rw_lock(v, true, true, true)
}
fn rw_tryr(v: &mut Vita) -> u32 {
    rw_lock(v, false, false, false)
}
fn rw_tryw(v: &mut Vita) -> u32 {
    rw_lock(v, true, false, false)
}
fn rw_runlock(v: &mut Vita) -> u32 {
    let id = v.a(0);
    let r = get!(v, id, Rw, err::UNKNOWN_RW);
    if r.readers == 0 {
        return err::RW_NOT_OWNED;
    }
    r.readers -= 1;
    if r.readers == 0 {
        rw_next(v, id);
    }
    0
}
fn rw_wunlock(v: &mut Vita) -> u32 {
    let (id, t) = (v.a(0), v.cur);
    let r = get!(v, id, Rw, err::UNKNOWN_RW);
    if r.writer != t {
        return err::RW_NOT_OWNED;
    }
    r.writer = 0;
    rw_next(v, id);
    0
}
fn rw_info(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    let n = v.waiters(|w| matches!(w, Wait::RwRead(i) if i == id)).len() as u32;
    let k = v.waiters(|w| matches!(w, Wait::RwWrite(i) if i == id)).len() as u32;
    let r = get!(v, id, Rw, err::UNKNOWN_RW);
    let (name, l) = (r.name.clone(), [r.attr, if r.writer != 0 { -1i32 as u32 } else { r.readers as u32 }, r.writer, n, k]);
    info_head(v, p, id, &name, &l);
    0
}

// --- Tubes ---

fn pipe_create(v: &mut Vita) -> u32 {
    let (name, attr, size) = (v.mem.cstr(v.a(0)), v.a(2), v.a(3));
    // Taille en pages de 4 Ko au-dessous de la page.
    let size = if size < 0x1000 { size.max(1) * 0x1000 } else { size };
    v.add(Obj::Pipe(Pipe { name, attr, size: size as usize, data: VecDeque::new() }))
}
fn pipe_delete(v: &mut Vita) -> u32 {
    let id = v.a(0);
    get!(v, id, Pipe, err::UNKNOWN_PIPE);
    cancel(v, err::WAIT_DELETE, |w| matches!(w, Wait::Send(i, ..) | Wait::Recv(i, ..) if i == id));
    v.objs.remove(&id);
    0
}
/// Envoi : octets déposés, ou None s'il faut attendre. Mode 1 : tout ; 0 : ce qui tient.
fn pipe_put(v: &mut Vita, id: u32, p: u32, n: u32, mode: u32) -> Option<u32> {
    let m = v.mem;
    let Some(Obj::Pipe(x)) = v.objs.get_mut(&id) else { return Some(0) };
    let room = x.size - x.data.len();
    if n != 0 && (room == 0 || (mode & 1 != 0 && room < n as usize && n as usize <= x.size)) {
        return None;
    }
    let k = (n as usize).min(room);
    x.data.extend(m.slice(p, k as u32));
    Some(k as u32)
}
fn pipe_get(v: &mut Vita, id: u32, p: u32, n: u32, mode: u32) -> Option<u32> {
    let m = v.mem;
    let Some(Obj::Pipe(x)) = v.objs.get_mut(&id) else { return Some(0) };
    if n != 0 && (x.data.is_empty() || (mode & 1 != 0 && x.data.len() < n as usize && n as usize <= x.size)) {
        return None;
    }
    let k = (n as usize).min(x.data.len());
    let d: Vec<u8> = x.data.drain(..k).collect();
    m.slice_mut(p, k as u32).copy_from_slice(&d);
    Some(k as u32)
}
/// Réveille les fils qu'un transfert a débloqués, jusqu'à ce que plus rien ne bouge.
fn pipe_pump(v: &mut Vita, id: u32) {
    loop {
        let mut moved = false;
        for t in v.waiters(|w| matches!(w, Wait::Send(i, ..) | Wait::Recv(i, ..) if i == id)) {
            let (r, out) = match v.thread(t).map(|t| t.wait) {
                Some(Wait::Send(_, p, n, mode, out)) => (pipe_put(v, id, p, n, mode), out),
                Some(Wait::Recv(_, p, n, mode, out)) => (pipe_get(v, id, p, n, mode), out),
                _ => continue,
            };
            if let Some(k) = r {
                if out != 0 {
                    v.mem.w32(out, k);
                }
                v.wake(t, 0);
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
}
fn pipe_xfer(v: &mut Vita, send: bool, wait: bool, cb: bool) -> u32 {
    if cb && v.run_callback() {
        return 0;
    }
    let (id, p, n, mode, out, to) = (v.a(0), v.a(1), v.a(2), v.a(3), v.a(4), v.a(5));
    let size = get!(v, id, Pipe, err::UNKNOWN_PIPE).size;
    if n as usize > size || !v.mem.ok(p, n.max(1)) {
        return err::ILLEGAL_SIZE;
    }
    let r = if send { pipe_put(v, id, p, n, mode) } else { pipe_get(v, id, p, n, mode) };
    match r {
        Some(k) => {
            if out != 0 {
                v.mem.w32(out, k);
            }
            pipe_pump(v, id);
            0
        }
        None if wait => v.wait(if send { Wait::Send(id, p, n, mode, out) } else { Wait::Recv(id, p, n, mode, out) }, to, cb),
        None => {
            if send { err::PIPE_FULL } else { err::PIPE_EMPTY }
        }
    }
}
fn pipe_send(v: &mut Vita) -> u32 {
    pipe_xfer(v, true, true, false)
}
fn pipe_send_cb(v: &mut Vita) -> u32 {
    pipe_xfer(v, true, true, true)
}
fn pipe_try_send(v: &mut Vita) -> u32 {
    pipe_xfer(v, true, false, false)
}
fn pipe_recv(v: &mut Vita) -> u32 {
    pipe_xfer(v, false, true, false)
}
fn pipe_recv_cb(v: &mut Vita) -> u32 {
    pipe_xfer(v, false, true, true)
}
fn pipe_try_recv(v: &mut Vita) -> u32 {
    pipe_xfer(v, false, false, false)
}
fn pipe_cancel(v: &mut Vita) -> u32 {
    let (id, ps, pr) = (v.a(0), v.a(1), v.a(2));
    get!(v, id, Pipe, err::UNKNOWN_PIPE).data.clear();
    let s = cancel(v, err::WAIT_CANCEL, |w| matches!(w, Wait::Send(i, ..) if i == id));
    let r = cancel(v, err::WAIT_CANCEL, |w| matches!(w, Wait::Recv(i, ..) if i == id));
    for (p, n) in [(ps, s), (pr, r)] {
        if p != 0 {
            v.mem.w32(p, n);
        }
    }
    0
}
fn pipe_info(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    let s = v.waiters(|w| matches!(w, Wait::Send(i, ..) if i == id)).len() as u32;
    let r = v.waiters(|w| matches!(w, Wait::Recv(i, ..) if i == id)).len() as u32;
    let x = get!(v, id, Pipe, err::UNKNOWN_PIPE);
    let (name, l) = (x.name.clone(), [x.attr, x.size as u32, (x.size - x.data.len()) as u32, s, r]);
    info_head(v, p, id, &name, &l);
    0
}

// --- Rappels, signaux, minuteries ---

fn cb_create(v: &mut Vita) -> u32 {
    let (name, func, common) = (v.mem.cstr(v.a(0)), v.a(2), v.a(3));
    let thread = v.cur;
    let id = v.add(Obj::Callback(Callback { name, thread, func, common, notifier: 0, count: 0, arg: 0 }));
    if let Some(t) = v.thread_mut(thread) {
        t.callbacks.push(id);
    }
    id
}
fn cb_delete(v: &mut Vita) -> u32 {
    let id = v.a(0);
    get!(v, id, Callback, err::UNKNOWN_CB);
    v.delete_callback(id);
    0
}
fn cb_notify(v: &mut Vita) -> u32 {
    let (id, arg) = (v.a(0), v.a(1));
    v.notify(id, 0xFFFF_FFFF, arg)
}
fn cb_cancel(v: &mut Vita) -> u32 {
    let id = v.a(0);
    let c = get!(v, id, Callback, err::UNKNOWN_CB);
    c.count = 0;
    c.arg = 0;
    0
}
fn cb_count(v: &mut Vita) -> u32 {
    let id = v.a(0);
    get!(v, id, Callback, err::UNKNOWN_CB).count
}
fn cb_info(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    let c = get!(v, id, Callback, err::UNKNOWN_CB);
    let (name, l) = (c.name.clone(), [c.thread, c.func, c.common, c.count, c.arg]);
    info_head(v, p, id, &name, &l);
    0
}
/// Nombre de rappels exécutés : 1 au retour du dernier lancé.
fn cb_check(v: &mut Vita) -> u32 {
    v.run_callback();
    0
}
fn signal_wait(v: &mut Vita) -> u32 {
    let (to, id) = (v.a(2), v.cur);
    if let Some(t) = v.thread_mut(id) {
        if t.signal {
            t.signal = false;
            return 0;
        }
    }
    v.wait(Wait::Signal, to, false)
}
fn signal_send(v: &mut Vita) -> u32 {
    let id = v.a(0);
    let Some(t) = v.thread_mut(id) else { return err::UNKNOWN_THREAD };
    if t.state == State::Waiting && t.wait == Wait::Signal {
        v.wake(id, 0);
    } else if t.signal {
        return err::SIGNAL_SENT;
    } else {
        t.signal = true;
    }
    0
}
fn timer_create(v: &mut Vita) -> u32 {
    let (name, attr) = (v.mem.cstr(v.a(0)), v.a(1));
    v.add(Obj::Timer(Timer { name, attr, base: 0, running: false, value: 0, interval: 0, repeat: false, pulse: false, event: false, gen: 0 }))
}
fn timer_delete(v: &mut Vita) -> u32 {
    let id = v.a(0);
    get!(v, id, Timer, err::UNKNOWN_TIMER);
    cancel(v, err::WAIT_DELETE, |w| matches!(w, Wait::Timer(i, _) if i == id));
    v.objs.remove(&id);
    0
}
fn timer_start(v: &mut Vita) -> u32 {
    let (id, now) = (v.a(0), v.now_us());
    let t = get!(v, id, Timer, err::UNKNOWN_TIMER);
    if t.running {
        return 1;
    }
    t.running = true;
    t.base = now;
    let (gen, iv) = (t.gen, t.interval);
    if iv != 0 {
        v.schedule(iv * MHZ, Ev::Timer(id, gen));
    }
    0
}
fn timer_stop(v: &mut Vita) -> u32 {
    let (id, now) = (v.a(0), v.now_us());
    let t = get!(v, id, Timer, err::UNKNOWN_TIMER);
    if !t.running {
        return 1;
    }
    t.value += now - t.base;
    t.running = false;
    t.gen += 1;
    0
}
fn timer_value(v: &mut Vita, id: u32) -> u64 {
    let now = v.now_us();
    match v.objs.get(&id) {
        Some(Obj::Timer(t)) => t.value + if t.running { now - t.base } else { 0 },
        _ => 0,
    }
}
fn timer_get(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    get!(v, id, Timer, err::UNKNOWN_TIMER);
    let t = timer_value(v, id);
    v.mem.w64(p, t);
    0
}
fn timer_get_wide(v: &mut Vita) -> u32 {
    let id = v.a(0);
    let t = timer_value(v, id);
    v.ret64(t)
}
fn timer_event_set(v: &mut Vita) -> u32 {
    // (minuterie, genre, adresse de l'intervalle, répétition)
    let (id, kind, p, rep) = (v.a(0), v.a(1), v.a(2), v.a(3));
    let iv = v.mem.r64(p);
    let t = get!(v, id, Timer, err::UNKNOWN_TIMER);
    t.pulse = kind == 1;
    t.interval = iv;
    t.repeat = rep != 0;
    t.gen += 1;
    let (gen, run) = (t.gen, t.running);
    if run && iv != 0 {
        v.schedule(iv * MHZ, Ev::Timer(id, gen));
    }
    0
}
fn timer_wait(v: &mut Vita) -> u32 {
    let (id, out, to) = (v.a(0), v.a(1), v.a(2));
    let t = get!(v, id, Timer, err::UNKNOWN_TIMER);
    if t.event {
        t.event = t.attr & 0x100 != 0;
        return 0;
    }
    v.wait(Wait::Timer(id, out), to, false)
}
fn timer_clear(v: &mut Vita) -> u32 {
    let id = v.a(0);
    get!(v, id, Timer, err::UNKNOWN_TIMER).event = false;
    0
}
fn zero(_: &mut Vita) -> u32 {
    0
}

pub const TABLE: &[(&str, F)] = &[
    ("sceKernelCreateSema", sema_create),
    ("sceKernelDeleteSema", sema_delete),
    ("sceKernelCloseSema", zero),
    ("sceKernelWaitSema", sema_wait),
    ("sceKernelWaitSemaCB", sema_wait_cb),
    ("sceKernelPollSema", sema_poll),
    ("sceKernelSignalSema", sema_signal),
    ("sceKernelCancelSema", sema_cancel),
    ("sceKernelGetSemaInfo", sema_info),
    ("sceKernelCreateEventFlag", evf_create),
    ("sceKernelDeleteEventFlag", evf_delete),
    ("sceKernelCloseEventFlag", zero),
    ("sceKernelSetEventFlag", evf_set),
    ("sceKernelClearEventFlag", evf_clear_bits),
    ("sceKernelWaitEventFlag", evf_wait),
    ("sceKernelWaitEventFlagCB", evf_wait_cb),
    ("sceKernelPollEventFlag", evf_poll),
    ("sceKernelCancelEventFlag", evf_cancel),
    ("sceKernelGetEventFlagInfo", evf_info),
    ("sceKernelCreateMutex", mutex_create),
    ("sceKernelDeleteMutex", mutex_delete),
    ("sceKernelCloseMutex", zero),
    ("sceKernelLockMutex", mutex_lock),
    ("sceKernelLockMutexCB", mutex_lock_cb),
    ("sceKernelTryLockMutex", mutex_try),
    ("sceKernelUnlockMutex", mutex_unlock),
    ("sceKernelCancelMutex", mutex_cancel),
    ("sceKernelGetMutexInfo", mutex_info),
    ("sceKernelCreateLwMutex", lw_create),
    ("sceKernelDeleteLwMutex", lw_delete),
    ("sceKernelLockLwMutex", lw_lock),
    ("sceKernelLockLwMutexCB", lw_lock_cb),
    ("sceKernelTryLockLwMutex", lw_try),
    ("sceKernelUnlockLwMutex", lw_unlock),
    ("sceKernelUnlockLwMutex2", lw_unlock),
    ("sceKernelGetLwMutexInfo", lw_info),
    ("sceKernelCreateCond", cond_create),
    ("sceKernelDeleteCond", cond_delete),
    ("sceKernelWaitCond", cond_wait),
    ("sceKernelWaitCondCB", cond_wait_cb),
    ("sceKernelSignalCond", cond_signal),
    ("sceKernelSignalCondAll", cond_all),
    ("sceKernelSignalCondTo", cond_to),
    ("sceKernelGetCondInfo", cond_info),
    ("sceKernelCreateLwCond", lwc_create),
    ("sceKernelDeleteLwCond", lwc_delete),
    ("sceKernelWaitLwCond", lwc_wait),
    ("sceKernelWaitLwCondCB", lwc_wait),
    ("sceKernelSignalLwCond", lwc_signal),
    ("sceKernelSignalLwCondAll", lwc_all),
    ("sceKernelSignalLwCondTo", lwc_to),
    ("sceKernelCreateRWLock", rw_create),
    ("sceKernelDeleteRWLock", rw_delete),
    ("sceKernelLockReadRWLock", rw_rlock),
    ("sceKernelLockReadRWLockCB", rw_rlock_cb),
    ("sceKernelLockWriteRWLock", rw_wlock),
    ("sceKernelLockWriteRWLockCB", rw_wlock_cb),
    ("sceKernelTryLockReadRWLock", rw_tryr),
    ("sceKernelTryLockWriteRWLock", rw_tryw),
    ("sceKernelUnlockReadRWLock", rw_runlock),
    ("sceKernelUnlockWriteRWLock", rw_wunlock),
    ("sceKernelGetRWLockInfo", rw_info),
    ("sceKernelCreateMsgPipe", pipe_create),
    ("sceKernelDeleteMsgPipe", pipe_delete),
    ("sceKernelSendMsgPipe", pipe_send),
    ("sceKernelSendMsgPipeCB", pipe_send_cb),
    ("sceKernelTrySendMsgPipe", pipe_try_send),
    ("sceKernelReceiveMsgPipe", pipe_recv),
    ("sceKernelReceiveMsgPipeCB", pipe_recv_cb),
    ("sceKernelTryReceiveMsgPipe", pipe_try_recv),
    ("sceKernelCancelMsgPipe", pipe_cancel),
    ("sceKernelGetMsgPipeInfo", pipe_info),
    ("sceKernelCreateCallback", cb_create),
    ("sceKernelDeleteCallback", cb_delete),
    ("sceKernelNotifyCallback", cb_notify),
    ("sceKernelCancelCallback", cb_cancel),
    ("sceKernelGetCallbackCount", cb_count),
    ("sceKernelGetCallbackInfo", cb_info),
    ("sceKernelCheckCallback", cb_check),
    ("sceKernelWaitSignal", signal_wait),
    ("sceKernelSendSignal", signal_send),
    ("sceKernelCreateTimer", timer_create),
    ("sceKernelDeleteTimer", timer_delete),
    ("sceKernelStartTimer", timer_start),
    ("sceKernelStopTimer", timer_stop),
    ("sceKernelGetTimerTime", timer_get),
    ("sceKernelGetTimerTimeWide", timer_get_wide),
    ("sceKernelSetTimerEvent", timer_event_set),
    ("sceKernelWaitTimer", timer_wait),
    ("sceKernelPollTimer", timer_clear),
    ("sceKernelClearTimer", timer_clear),
];
