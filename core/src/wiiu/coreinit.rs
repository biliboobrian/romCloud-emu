//! coreinit : fils, objets de synchronisation, alarmes, temps, opérations atomiques, cache, texte formaté.
use super::mem::*;
use super::os::*;

pub fn ns_to_cycles(ns: u64) -> u64 {
    (ns as u128 * CLOCK as u128 / 1_000_000_000) as u64
}
/// Temps de Cafe (pas depuis 2000).
pub fn os_time(os: &Os) -> u64 {
    os.base_time + os.tb()
}
fn cycles_at(os: &Os, time: u64) -> u64 {
    time.saturating_sub(os.base_time).saturating_mul(TB_DIV)
}

// --- Fils ---

fn create_thread(os: &mut Os) {
    let (t, entry, argc, argv, sp, size, prio, attr) = (os.a(0), os.a(1), os.a(2), os.a(3), os.a(4), os.a(5), os.a(6) as i32, os.a(7));
    if !(0..32).contains(&prio) {
        return os.ret(0);
    }
    let me = os.cur();
    let attr = if attr & 7 == 0 { attr | 1 << os.core } else { attr };
    let _ = me;
    let i = os.add_thread(t, entry, sp, size, prio, attr);
    os.threads[i].ctx.r[3] = argc;
    os.threads[i].ctx.r[4] = argv;
    os.ret(1)
}
fn run_thread(os: &mut Os) {
    let (a, entry, argc, argv) = (os.a(0), os.a(1), os.a(2), os.a(3));
    if os.thread(a).is_some() {
        return os.ret(0);
    }
    let (sp, n) = (os.mem.r32(a + T_STACK0), os.mem.r32(a + T_STACK1));
    let (p, at) = (os.mem.r32(a + T_BASE_PRIO) as i32, os.mem.r8(a + T_ATTR) as u32);
    let name = os.mem.r32(a + T_NAME);
    let i = os.add_thread(a, entry, sp, sp.wrapping_sub(n), p, at);
    os.mem.w32(a + T_NAME, name);
    os.threads[i].ctx.r[3] = argc;
    os.threads[i].ctx.r[4] = argv;
    resume(os, i, 1);
    os.ret(1)
}
/// Fils par défaut des cœurs 0 et 2 (jamais lancés : OSRunThread) et fil principal du cœur 1.
pub fn default_threads(os: &mut Os, entry: u32, stack: u32) {
    for k in [0u32, 2, 1] {
        let a = os.sys_alloc(T_SIZE, 64);
        // Le titre hôte des programmes libres donne une grande pile au fil principal.
        let n = if k == 1 { stack.max(0x10_0000) } else { 0x1_0000 };
        let sp = if n >= 0x10_0000 {
            os.ld.data_next = (os.ld.data_next + n + 0xFFF) & !0xFFF;
            os.ld.data_next
        } else {
            os.sys_alloc(n, 64) + n
        };
        let i = os.add_thread(a, entry, sp, n, 16, 1 << k);
        let s = os.sys_str(&format!("Default Core {k}"));
        os.mem.w32(a + T_NAME, s);
        os.io.default_thread[k as usize] = a;
        if k == 1 {
            os.main = i;
            os.threads[i].suspend = 0;
            os.mem.w32(a + T_SUSPEND, 0);
        } else {
            os.threads[i].state = State::Dead;
            os.mem.w8(a + T_STATE, 0);
            os.mem.w32(a + T_STACK1, n);
            os.mem.w32(a + T_STACK1, sp - n);
        }
    }
}
fn resume(os: &mut Os, i: usize, n: i32) -> i32 {
    let old = os.threads[i].suspend;
    os.threads[i].suspend = (old - n).max(0);
    let (a, s) = (os.threads[i].addr, os.threads[i].suspend);
    os.mem.w32(a + T_SUSPEND, s as u32);
    if s == 0 && old > 0 {
        os.ready(i);
    }
    old
}
fn suspend(os: &mut Os, i: usize) -> i32 {
    let old = os.threads[i].suspend;
    os.threads[i].suspend += 1;
    let a = os.threads[i].addr;
    os.mem.w32(a + T_SUSPEND, old as u32 + 1);
    match os.threads[i].state {
        State::Running if os.current[os.core] == Some(i) => os.recheck(),
        State::Running => os.end_slice(),
        _ => {}
    }
    old
}
/// Fil désigné par un argument (0 : le fil courant).
fn th(os: &Os, k: usize) -> Option<usize> {
    match os.a(k) {
        0 => Some(os.cur()),
        a => os.thread(a),
    }
}
pub fn exit_thread(os: &mut Os, v: u32) {
    let t = os.cur();
    let a = os.threads[t].addr;
    os.mem.w32(a + T_EXIT, v);
    if t == os.main {
        os.exited = Some(format!("programme terminé (code {})", v as i32));
        os.finish_current();
        return os.end_slice();
    }
    let cb = os.mem.r32(a + T_CLEANUP);
    if cb != 0 {
        os.mem.w32(a + T_CLEANUP, 0);
        let sp = os.mem.r32(a + T_STACK1);
        return os.call(cb, &[a, sp], Box::new(|os, _| finish_thread(os)));
    }
    finish_thread(os)
}
fn finish_thread(os: &mut Os) {
    let t = os.cur();
    let a = os.threads[t].addr;
    let v = os.mem.r32(a + T_EXIT);
    end_thread(os, t, a, v);
    os.finish_current();
}
fn end_thread(os: &mut Os, t: usize, a: u32, v: u32) {
    for w in os.waiters(|w| w == Wait::Join(a)) {
        let out = os.threads[w].ctx.r[4];
        if out != 0 {
            os.mem.w32(out, v);
        }
        os.wake(w, Some(1));
    }
    let d = os.mem.r32(a + T_DEALLOC);
    if os.threads[t].detached && d != 0 {
        let (k, sp) = (os.core, os.mem.r32(a + T_STACK1));
        os.service(k, d, [a, sp, 0, 0]);
    }
}
fn join_thread(os: &mut Os) {
    let (a, out) = (os.a(0), os.a(1));
    match os.any_thread(a) {
        Some(i) if os.threads[i].state != State::Dead => os.block(Wait::Join(a), None),
        Some(i) if !os.threads[i].detached => {
            os.threads[i].detached = true;
            os.mem.w8(a + T_STATE, 0);
            if out != 0 {
                let v = os.mem.r32(a + T_EXIT);
                os.mem.w32(out, v);
            }
            os.ret(1)
        }
        _ => os.ret(0),
    }
}
fn cancel_thread(os: &mut Os) {
    let Some(i) = th(os, 0) else { return };
    let a = os.threads[i].addr;
    if os.mem.r32(a + T_CANCEL_STATE) != 0 {
        if i == os.cur() {
            return exit_thread(os, u32::MAX);
        }
        kill(os, i);
    } else {
        os.mem.w32(a + T_REQUEST, 2);
    }
}
fn kill(os: &mut Os, i: usize) {
    let a = os.threads[i].addr;
    os.mem.w32(a + T_EXIT, u32::MAX);
    for k in 0..3 {
        if os.current[k] == Some(i) {
            os.current[k] = None;
            os.end_slice();
        }
    }
    os.threads[i].state = State::Dead;
    os.threads[i].calls.clear();
    let d = os.threads[i].detached;
    os.mem.w8(a + T_STATE, if d { 0 } else { 8 });
    end_thread(os, i, a, u32::MAX);
}
pub fn set_prio(os: &mut Os, i: usize, p: i32) {
    os.threads[i].prio = p;
    let a = os.threads[i].addr;
    os.mem.w32(a + T_PRIO, p as u32);
    match os.threads[i].state {
        State::Ready => os.ready(i),
        State::Running => {
            if os.current[os.core] == Some(i) {
                os.recheck()
            } else {
                os.end_slice()
            }
        }
        _ => {}
    }
}

/// Une attente a atteint son échéance.
pub fn timed_out(os: &mut Os, t: usize) {
    match os.threads[t].wait {
        Wait::Cond(_, m, n, fast) => cond_resume(os, t, m, n, fast),
        Wait::Sleep => os.wake(t, None),
        Wait::Alarm(_) => os.wake(t, Some(0)),
        _ => os.wake(t, Some(0)),
    }
}

// --- Mutex ---

const M_OWNER: u32 = 0x1C;
const M_COUNT: u32 = 0x20;

fn mutex_wait(a: u32, fast: bool) -> Wait {
    if fast {
        Wait::FastMutex(a)
    } else {
        Wait::Mutex(a)
    }
}
fn lock(os: &mut Os, m: u32, fast: bool) {
    let me = os.cur_addr();
    let o = os.mem.r32(m + M_OWNER);
    if o == 0 || o == me {
        os.mem.w32(m + M_OWNER, me);
        let n = os.mem.r32(m + M_COUNT);
        os.mem.w32(m + M_COUNT, n + 1);
        return;
    }
    // Héritage de priorité.
    if let Some(k) = os.thread(o) {
        let p = os.threads[os.cur()].prio;
        if os.threads[k].prio > p {
            set_prio(os, k, p);
        }
    }
    os.block(mutex_wait(m, fast), None);
}
fn try_lock(os: &mut Os, m: u32) {
    let me = os.cur_addr();
    let o = os.mem.r32(m + M_OWNER);
    if o == 0 || o == me {
        os.mem.w32(m + M_OWNER, me);
        let n = os.mem.r32(m + M_COUNT);
        os.mem.w32(m + M_COUNT, n + 1);
        os.ret(1)
    } else {
        os.ret(0)
    }
}
/// Donne le mutex libre au premier fil qui l'attend.
fn pass(os: &mut Os, m: u32, fast: bool) {
    let w = os.waiters(|w| w == mutex_wait(m, fast));
    match w.first() {
        Some(&t) => {
            let a = os.threads[t].addr;
            os.mem.w32(m + M_OWNER, a);
            // Profondeur gardée par une attente de condition.
            let n = os.threads[t].on_wake.take().unwrap_or(1);
            os.mem.w32(m + M_COUNT, n);
            os.wake(t, None);
        }
        None => {
            os.mem.w32(m + M_OWNER, 0);
            os.mem.w32(m + M_COUNT, 0);
        }
    }
}
fn unlock(os: &mut Os, m: u32, fast: bool) {
    let me = os.cur_addr();
    if os.mem.r32(m + M_OWNER) != me {
        return;
    }
    let n = os.mem.r32(m + M_COUNT).saturating_sub(1);
    os.mem.w32(m + M_COUNT, n);
    if n == 0 {
        let base = os.mem.r32(me + T_BASE_PRIO) as i32;
        let t = os.cur();
        if os.threads[t].prio != base && !os.threads[t].service {
            set_prio(os, t, base);
        }
        pass(os, m, fast);
    }
}
fn cond_wait(os: &mut Os, c: u32, m: u32, fast: bool, timeout: Option<u64>) {
    let n = os.mem.r32(m + M_COUNT).max(1);
    os.ret(1);
    pass(os, m, fast);
    os.block(Wait::Cond(c, m, n, fast), timeout);
}
/// Un fil sort d'une attente de condition : il reprend le mutex, ou l'attend.
fn cond_resume(os: &mut Os, t: usize, m: u32, n: u32, fast: bool) {
    if os.mem.r32(m + M_OWNER) == 0 {
        let a = os.threads[t].addr;
        os.mem.w32(m + M_OWNER, a);
        os.mem.w32(m + M_COUNT, n);
        os.wake(t, None);
    } else {
        os.threads[t].wait = mutex_wait(m, fast);
        os.threads[t].on_wake = Some(n);
        os.threads[t].token = u64::MAX;
    }
}
fn cond_signal(os: &mut Os, c: u32) {
    for t in os.waiters(|w| matches!(w, Wait::Cond(x, ..) if x == c)) {
        if let Wait::Cond(_, m, n, fast) = os.threads[t].wait {
            cond_resume(os, t, m, n, fast);
        }
    }
}

// --- Événements, sémaphores, messages ---

fn signal_event(os: &mut Os, e: u32, all: bool) {
    let auto = os.mem.r32(e + 0x20) != 0;
    let w = os.waiters(|w| w == Wait::Event(e));
    if os.mem.r32(e + 0xC) != 0 {
        return;
    }
    if !auto || w.is_empty() {
        os.mem.w32(e + 0xC, 1);
    }
    for (i, &t) in w.iter().enumerate() {
        if auto && i > 0 && !all {
            break;
        }
        os.wake(t, Some(1));
    }
}
fn wait_event(os: &mut Os, e: u32, timeout: Option<u64>) {
    if os.mem.r32(e + 0xC) != 0 {
        if os.mem.r32(e + 0x20) != 0 {
            os.mem.w32(e + 0xC, 0);
        }
        return os.ret(1);
    }
    os.block(Wait::Event(e), timeout)
}
fn send(os: &mut Os, q: u32, m: [u32; 4], flags: u32) -> bool {
    // Un récepteur attend : remise directe.
    if let Some(&t) = os.waiters(|w| matches!(w, Wait::Recv(x, _) if x == q)).first() {
        if let Wait::Recv(_, p) = os.threads[t].wait {
            for (i, v) in m.iter().enumerate() {
                os.mem.w32(p + 4 * i as u32, *v);
            }
        }
        os.wake(t, Some(1));
        return true;
    }
    let (buf, size, first, used) = (os.mem.r32(q + 0x2C), os.mem.r32(q + 0x30), os.mem.r32(q + 0x34), os.mem.r32(q + 0x38));
    if used >= size {
        return false;
    }
    let i = if flags & 2 != 0 {
        let f = (first + size - 1) % size;
        os.mem.w32(q + 0x34, f);
        f
    } else {
        (first + used) % size
    };
    for (k, v) in m.iter().enumerate() {
        os.mem.w32(buf + 16 * i + 4 * k as u32, *v);
    }
    os.mem.w32(q + 0x38, used + 1);
    true
}
pub fn send_message(os: &mut Os, q: u32, m: [u32; 4]) -> bool {
    send(os, q, m, 0)
}
fn receive(os: &mut Os, q: u32, p: u32, keep: bool) -> bool {
    let (buf, size, first, used) = (os.mem.r32(q + 0x2C), os.mem.r32(q + 0x30), os.mem.r32(q + 0x34), os.mem.r32(q + 0x38));
    if used == 0 {
        return false;
    }
    os.mem.copy(p, buf + 16 * first, 16);
    if keep {
        return true;
    }
    os.mem.w32(q + 0x34, (first + 1) % size);
    os.mem.w32(q + 0x38, used - 1);
    if let Some(&t) = os.waiters(|w| matches!(w, Wait::Send(x, ..) if x == q)).first() {
        if let Wait::Send(_, m, f) = os.threads[t].wait {
            send(os, q, m, f);
            os.wake(t, Some(1));
        }
    }
    true
}
pub fn init_queue(os: &mut Os, q: u32, buf: u32, n: u32) {
    os.mem.fill(q, 0, 0x3C);
    os.mem.put(q, b"mSgQ");
    os.mem.w32(q + 0x2C, buf);
    os.mem.w32(q + 0x30, n);
}

// --- Alarmes ---

fn set_alarm(os: &mut Os, a: u32, at: u64, period: u64, cb: u32) {
    let now = os_time(os);
    let mut at = at;
    if period > 0 && at < now {
        at += (now - at).div_ceil(period) * period;
    }
    os.mem.w32(a + 0xC, cb);
    os.mem.w64(a + 0x18, at);
    os.mem.w64(a + 0x28, period);
    os.mem.w64(a + 0x30, at);
    os.mem.w32(a + 0x3C, 1);
    os.mem.w32(a + 0x54, os.core as u32);
    arm(os, a, at);
}
fn arm(os: &mut Os, a: u32, time: u64) {
    let at = cycles_at(os, time).max(os.now() + 1);
    let k = os.events.len() as u64 + (os.calls << 20) + 1;
    os.alarms.insert(a, Alarm { token: k, at });
    os.push_event(at, Event::Alarm(a, k));
}
fn cancel_alarm(os: &mut Os, a: u32) -> bool {
    let r = os.alarms.remove(&a).is_some();
    os.mem.w32(a + 0x3C, 0);
    os.mem.w64(a + 0x28, 0);
    for t in os.waiters(|w| w == Wait::Alarm(a)) {
        os.wake(t, Some(0));
    }
    r
}
pub fn alarm_fired(os: &mut Os, a: u32, token: u64, _at: u64) {
    if os.alarms.get(&a).is_none_or(|x| x.token != token) {
        return;
    }
    os.alarms.remove(&a);
    let period = os.mem.r64(a + 0x28);
    let cb = os.mem.r32(a + 0xC);
    let core = os.mem.r32(a + 0x54).min(2) as usize;
    if period > 0 {
        let mut next = os.mem.r64(a + 0x18) + period;
        let now = os_time(os);
        if next <= now {
            next += (now - next) / period * period + period;
        }
        os.mem.w64(a + 0x18, next);
        os.calls += 1;
        arm(os, a, next);
    } else {
        os.mem.w32(a + 0x3C, 2);
    }
    for t in os.waiters(|w| w == Wait::Alarm(a)) {
        os.wake(t, Some(1));
    }
    if cb != 0 {
        os.service(core, cb, [a, os.threads[os.svc_thread[core]].addr, 0, 0]);
    }
}

// --- Dates ---

/// Jours depuis 1970 → (année, mois 1-12, jour).
fn civil(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m as u32, (doy - (153 * mp + 2) / 5 + 1) as u32)
}
fn days(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}
pub fn to_calendar(os: &mut Os, t: u64, p: u32) {
    let (s, sub) = (t / TB_HZ, t % TB_HZ);
    let us = sub * 1_000_000 / TB_HZ;
    let d = (s / 86400) as i64 + 10957;
    let (y, m, dd) = civil(d);
    let r = s % 86400;
    let v = [r % 60, r / 60 % 60, r / 3600, dd as u64, m as u64 - 1, y as u64, (d + 4).rem_euclid(7) as u64, (d - days(y, 1, 1)) as u64, us / 1000, us % 1000];
    for (i, x) in v.into_iter().enumerate() {
        os.mem.w32(p + 4 * i as u32, x as u32);
    }
}
fn from_calendar(os: &Os, p: u32) -> u64 {
    let g = |i: u32| os.mem.r32(p + 4 * i) as i32 as i64;
    let months = g(5) * 12 + g(4);
    let d = days(months.div_euclid(12), months.rem_euclid(12) + 1, 1) + g(3) - 1 - 10957;
    let s = d * 86400 + g(2) * 3600 + g(1) * 60 + g(0);
    let us = g(8) * 1000 + g(9);
    (s.max(0) as u64) * TB_HZ + (us.max(0) as u64) * TB_HZ / 1_000_000
}

// --- Texte formaté ---

/// Arguments variables : registres puis pile, ou va_list.
pub struct Args {
    gpr: usize,
    fpr: usize,
    stack: u32,
    /// Zone de sauvegarde des registres d'une va_list (0 : registres courants).
    save: u32,
}
impl Args {
    pub fn regs(os: &Os, first: usize) -> Args {
        Args { gpr: first, fpr: 0, stack: os.c().s.r[1] + 8, save: 0 }
    }
    pub fn list(os: &Os, p: u32) -> Args {
        Args { gpr: os.mem.r8(p) as usize, fpr: os.mem.r8(p + 1) as usize, stack: os.mem.r32(p + 4), save: os.mem.r32(p + 8) }
    }
    fn int(&mut self, os: &Os) -> u32 {
        if self.gpr < 8 {
            self.gpr += 1;
            return if self.save != 0 { os.mem.r32(self.save + 4 * (self.gpr as u32 - 1)) } else { os.c().s.r[2 + self.gpr] };
        }
        self.stack += 4;
        os.mem.r32(self.stack - 4)
    }
    fn long(&mut self, os: &Os) -> u64 {
        if self.gpr < 8 {
            self.gpr += self.gpr & 1;
        }
        if self.gpr >= 8 {
            self.stack = (self.stack + 7) & !7;
        }
        let h = self.int(os);
        (h as u64) << 32 | self.int(os) as u64
    }
    fn float(&mut self, os: &Os) -> f64 {
        if self.fpr < 8 {
            self.fpr += 1;
            return f64::from_bits(if self.save != 0 { os.mem.r64(self.save + 32 + 8 * (self.fpr as u32 - 1)) } else { os.c().s.f[self.fpr][0] });
        }
        self.stack = (self.stack + 7) & !7;
        self.stack += 8;
        f64::from_bits(os.mem.r64(self.stack - 8))
    }
}
fn pad(s: String, width: usize, left: bool, zero: bool) -> String {
    let n = s.chars().count();
    if n >= width {
        s
    } else if left {
        s + &" ".repeat(width - n)
    } else if zero {
        let (sign, body) = match s.chars().next() {
            Some(c @ ('-' | '+' | ' ')) => (c.to_string(), s[1..].to_string()),
            _ => (String::new(), s),
        };
        sign + &"0".repeat(width - n) + &body
    } else {
        " ".repeat(width - n) + &s
    }
}
pub fn exp_form(v: f64, prec: usize, up: bool) -> String {
    let s = format!("{v:.prec$e}");
    let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    format!("{m}{}{}{:02}", if up { 'E' } else { 'e' }, if e < 0 { '-' } else { '+' }, e.abs())
}
pub fn format(os: &Os, f: u32, mut a: Args) -> String {
    let fmt = os.mem.cstr(f);
    let mut o: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < fmt.len() {
        if fmt[i] != b'%' {
            o.push(fmt[i]);
            i += 1;
            continue;
        }
        i += 1;
        let (mut left, mut zero, mut plus, mut space, mut alt) = (false, false, false, false, false);
        while i < fmt.len() {
            match fmt[i] {
                b'-' => left = true,
                b'0' => zero = true,
                b'+' => plus = true,
                b' ' => space = true,
                b'#' => alt = true,
                _ => break,
            }
            i += 1;
        }
        let mut num = |i: &mut usize, a: &mut Args| -> Option<i32> {
            if fmt.get(*i) == Some(&b'*') {
                *i += 1;
                return Some(a.int(os) as i32);
            }
            let s = *i;
            while *i < fmt.len() && fmt[*i].is_ascii_digit() {
                *i += 1;
            }
            (*i > s).then(|| String::from_utf8_lossy(&fmt[s..*i]).parse().unwrap_or(0))
        };
        let mut width = num(&mut i, &mut a).unwrap_or(0);
        if width < 0 {
            left = true;
            width = -width;
        }
        let mut prec = None;
        if fmt.get(i) == Some(&b'.') {
            i += 1;
            prec = Some(num(&mut i, &mut a).unwrap_or(0).max(0) as usize);
        }
        let mut longs = 0;
        let mut half = 0;
        while let Some(&c) = fmt.get(i) {
            match c {
                b'l' => longs += 1,
                b'j' => longs = 2,
                b'L' | b'q' => longs = 2,
                b'h' => half += 1,
                b'z' | b't' => {}
                _ => break,
            }
            i += 1;
        }
        let Some(&c) = fmt.get(i) else { break };
        i += 1;
        let w = width.min(4096) as usize;
        let sign = |neg: bool| if neg { "-" } else if plus { "+" } else if space { " " } else { "" };
        match c {
            b'd' | b'i' | b'u' | b'x' | b'X' | b'o' | b'p' => {
                let raw = if longs >= 2 && c != b'p' { a.long(os) } else { a.int(os) as u64 };
                let signed = matches!(c, b'd' | b'i');
                let v = match (longs >= 2, half, signed) {
                    (true, _, _) => raw as i64 as i128,
                    (_, 1, true) => raw as i16 as i128,
                    (_, 2, true) => raw as i8 as i128,
                    (_, 1, false) => raw as u16 as i128,
                    (_, 2, false) => raw as u8 as i128,
                    (_, _, true) => raw as i32 as i128,
                    _ => raw as i128,
                };
                let mag = if signed { v.unsigned_abs() } else { raw as u128 & if longs >= 2 { u64::MAX as u128 } else if half == 1 { 0xFFFF } else if half == 2 { 0xFF } else { 0xFFFF_FFFF } };
                let mut s = match c {
                    b'x' | b'p' => format!("{mag:x}"),
                    b'X' => format!("{mag:X}"),
                    b'o' => format!("{mag:o}"),
                    _ => format!("{mag}"),
                };
                if let Some(p) = prec {
                    if s.len() < p {
                        s = "0".repeat(p - s.len()) + &s;
                    }
                    if p == 0 && mag == 0 {
                        s.clear();
                    }
                }
                if (alt && mag != 0 || c == b'p') && matches!(c, b'x' | b'X' | b'p') {
                    s = if c == b'X' { "0X" } else { "0x" }.to_string() + &s;
                }
                if signed {
                    s = sign(v < 0).to_string() + &s;
                }
                o.extend(pad(s, w, left, zero && prec.is_none()).bytes());
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
                let v = a.float(os);
                let p = prec.unwrap_or(6);
                let m = v.abs();
                let mut s = if v.is_nan() {
                    "nan".into()
                } else if v.is_infinite() {
                    "inf".into()
                } else if matches!(c, b'f' | b'F') {
                    format!("{m:.p$}")
                } else if matches!(c, b'e' | b'E') {
                    exp_form(m, p, c == b'E')
                } else {
                    let p = p.max(1);
                    let e: i32 = if m == 0.0 { 0 } else { exp_form(m, p - 1, false).split_once('e').map_or(0, |x| x.1.parse().unwrap_or(0)) };
                    let mut s = if e < -4 || e >= p as i32 { exp_form(m, p - 1, c == b'G') } else { format!("{m:.*}", (p as i32 - 1 - e).max(0) as usize) };
                    if !alt && s.contains('.') {
                        let (body, tail) = match s.find(['e', 'E']) {
                            Some(k) => (s[..k].to_string(), s[k..].to_string()),
                            None => (s.clone(), String::new()),
                        };
                        s = body.trim_end_matches('0').trim_end_matches('.').to_string() + &tail;
                    }
                    s
                };
                s = sign(v.is_sign_negative() && !v.is_nan()).to_string() + &s;
                o.extend(pad(s, w, left, zero && v.is_finite()).bytes());
            }
            b's' => {
                let p = a.int(os);
                let mut s = if p == 0 { b"(null)".to_vec() } else { os.mem.cstr(p) };
                if let Some(p) = prec {
                    s.truncate(p);
                }
                let n = w.saturating_sub(s.len());
                if !left {
                    o.resize(o.len() + n, b' ');
                }
                o.extend(&s);
                if left {
                    o.resize(o.len() + n, b' ');
                }
            }
            b'c' => {
                let v = a.int(os) as u8;
                let n = w.saturating_sub(1);
                if !left {
                    o.resize(o.len() + n, b' ');
                }
                o.push(v);
                if left {
                    o.resize(o.len() + n, b' ');
                }
            }
            b'n' => {
                let p = a.int(os);
                os.mem.w32(p, o.len() as u32);
            }
            b'%' => o.push(b'%'),
            _ => o.extend([b'%', c]),
        }
    }
    String::from_utf8_lossy(&o).into_owned()
}
fn report(os: &mut Os, s: String) {
    if std::env::var("WIIU_REPORT").is_ok() {
        eprint!("{s}");
    }
    os.io.report(&s);
}
fn fatal(os: &mut Os, s: String) {
    os.note(format!("OSFatal : {s}"));
    os.exited = Some(s);
    os.end_slice();
}

// --- Atomiques ---

fn rmw(os: &mut Os, f: impl Fn(u32, u32) -> u32) {
    let (p, v) = (os.a(0), os.a(1));
    let o = os.mem.r32(p);
    os.mem.w32(p, f(o, v));
    os.ret(o)
}
fn rmw64(os: &mut Os, f: impl Fn(u64, u64) -> u64) {
    let (p, v) = (os.a(0), os.a64(2));
    let o = os.mem.r64(p);
    os.mem.w64(p, f(o, v));
    os.ret64(o)
}
fn cas(os: &mut Os, out: bool) {
    let (p, c, n) = (os.a(0), os.a(1), os.a(2));
    let o = os.mem.r32(p);
    if out {
        let q = os.a(3);
        os.mem.w32(q, o);
    }
    if o == c {
        os.mem.w32(p, n);
    }
    os.ret((o == c) as u32)
}
fn cas64(os: &mut Os, out: bool) {
    let (p, c, n) = (os.a(0), os.a64(2), os.a64(4));
    let o = os.mem.r64(p);
    if out {
        let q = os.a(6);
        os.mem.w64(q, o);
    }
    if o == c {
        os.mem.w64(p, n);
    }
    os.ret((o == c) as u32)
}

// --- Verrous tournants ---

fn spin_try(os: &mut Os) -> bool {
    let (l, me) = (os.a(0), os.cur_addr());
    let o = os.mem.r32(l);
    if o == 0 {
        os.mem.w32(l, me);
        os.mem.w32(l + 8, 0);
        true
    } else if o == me {
        let n = os.mem.r32(l + 8);
        os.mem.w32(l + 8, n + 1);
        true
    } else {
        false
    }
}
fn spin_acquire(os: &mut Os) {
    if spin_try(os) {
        os.ret(1)
    } else {
        // Le propriétaire peut être un fil moins prioritaire du même cœur : le laisser avancer.
        let o = os.mem.r32(os.a(0));
        match os.thread(o) {
            Some(i) if os.threads[i].state == State::Ready && os.threads[i].affinity >> os.core & 1 != 0 => {
                let now = os.now();
                let c = os.c();
                c.npc = c.s.pc;
                os.block(Wait::Sleep, Some(now + 2000));
            }
            _ => os.spin(),
        }
    }
}
fn spin_release(os: &mut Os) {
    let (l, me) = (os.a(0), os.cur_addr());
    if os.mem.r32(l) == me {
        let n = os.mem.r32(l + 8);
        if n > 0 {
            os.mem.w32(l + 8, n - 1);
        } else {
            os.mem.w32(l, 0);
        }
    }
    os.ret(1)
}

// --- Coroutines ---

fn co_save(os: &mut Os, p: u32, nia: u32) {
    let c = os.c();
    let m = &os.mem;
    m.w32(p, nia);
    m.w32(p + 4, c.cr());
    m.w32(p + 8, c.gqr[1]);
    m.w32(p + 0xC, c.s.r[1]);
    m.w32(p + 0x10, c.s.r[2]);
    m.w32(p + 0x14, c.s.r[13]);
    for i in 0..18 {
        m.w32(p + 0x18 + 4 * i, c.s.r[14 + i as usize]);
        m.w64(p + 0x60 + 8 * i, c.s.f[14 + i as usize][0]);
        m.w64(p + 0xF0 + 8 * i, c.s.f[14 + i as usize][1]);
    }
}
fn co_load(os: &mut Os, p: u32, r: u32) {
    let c = os.c();
    let m = &os.mem;
    c.npc = m.r32(p);
    c.s.lr = c.npc;
    c.set_cr(m.r32(p + 4));
    c.gqr[1] = m.r32(p + 8);
    c.s.r[1] = m.r32(p + 0xC);
    c.s.r[2] = m.r32(p + 0x10);
    c.s.r[13] = m.r32(p + 0x14);
    for i in 0..18 {
        c.s.r[14 + i as usize] = m.r32(p + 0x18 + 4 * i);
        c.s.f[14 + i as usize] = [m.r64(p + 0x60 + 8 * i), m.r64(p + 0xF0 + 8 * i)];
    }
    c.s.r[3] = r;
}

// --- Files de tâches (MP) ---

fn mp_pop(os: &mut Os, q: u32) -> u32 {
    let (ready, idx, size, buf, max) = (os.mem.r32(q + 0xC), os.mem.r32(q + 0x24), os.mem.r32(q + 0x30), os.mem.r32(q + 0x38), os.mem.r32(q + 0x3C));
    if ready == 0 || idx >= size || os.mem.r32(q + 4) & 0xC != 0 {
        return 0;
    }
    let t = os.mem.r32(buf + 4 * (idx % max.max(1)));
    os.mem.w32(q + 0x24, idx + 1);
    os.mem.w32(q + 0xC, ready - 1);
    let r = os.mem.r32(q + 0x10);
    os.mem.w32(q + 0x10, r + 1);
    t
}
fn mp_done(os: &mut Os, q: u32) {
    let r = os.mem.r32(q + 0x10);
    os.mem.w32(q + 0x10, r.saturating_sub(1));
    let f = os.mem.r32(q + 0x18);
    os.mem.w32(q + 0x18, f + 1);
    if os.mem.r32(q + 0xC) == 0 && os.mem.r32(q + 0x10) == 0 {
        os.mem.w32(q + 4, 0x10);
    } else if os.mem.r32(q + 4) == 4 && os.mem.r32(q + 0x10) == 0 {
        os.mem.w32(q + 4, 8);
    }
    let st = os.mem.r32(q + 4);
    for t in os.waiters(|w| matches!(w, Wait::TaskQ(a, m) if a == q && m & st != 0)) {
        os.wake(t, Some(1));
    }
}
/// Exécute une tâche sur le fil courant, puis `then`.
fn mp_run(os: &mut Os, t: u32, q: u32, then: Box<dyn FnOnce(&mut Os) + Send>) {
    os.mem.w32(t + 8, 4);
    os.mem.w32(t + 0x1C, os.core as u32);
    let t0 = os.tb();
    let (f, a, b) = (os.mem.r32(t + 0xC), os.mem.r32(t + 0x10), os.mem.r32(t + 0x14));
    os.call(f, &[a, b], Box::new(move |os, r| {
        os.mem.w32(t + 0x18, r);
        os.mem.w32(t + 8, 8);
        let d = os.tb() - t0;
        os.mem.w64(t + 0x20, d);
        if q != 0 {
            mp_done(os, q);
        }
        then(os)
    }))
}
fn mp_run_queue(os: &mut Os, q: u32, n: u32) {
    if n == 0 {
        return os.ret(1);
    }
    match mp_pop(os, q) {
        0 => os.ret((os.mem.r32(q + 4) & 0xC == 0) as u32),
        t => mp_run(os, t, q, Box::new(move |os| mp_run_queue(os, q, n - 1))),
    }
}

/// Remplit le code traduit devenu faux (écritures suivies d'ICInvalidateRange).
fn ic_invalidate(os: &mut Os, a: u32, n: u32) {
    let c = os.c();
    let mut p = a & !31;
    while p < a.saturating_add(n) {
        c.code.invalidate_line(p);
        p += 32;
    }
    c.event |= crate::ppc::EV_MODE;
}

const NOP: Hle = |_| {};
const ZERO: Hle = |os| os.ret(0);
const ONE: Hle = |os| os.ret(1);

pub const TABLE: &[(&str, &str, Hle)] = &[
    // Fils
    ("coreinit", "OSCreateThread", create_thread),
    ("coreinit", "OSCreateThreadType", create_thread),
    ("coreinit", "__OSCreateThreadType", create_thread),
    ("coreinit", "OSRunThread", run_thread),
    ("coreinit", "OSResumeThread", |os| match os.thread(os.a(0)) {
        Some(i) => {
            let r = resume(os, i, 1);
            os.ret(r as u32)
        }
        None => os.ret(0),
    }),
    ("coreinit", "OSContinueThread", |os| {
        if let Some(i) = os.thread(os.a(0)) {
            let n = os.threads[i].suspend;
            resume(os, i, n);
        }
    }),
    ("coreinit", "OSSuspendThread", |os| match os.thread(os.a(0)) {
        Some(i) => {
            let r = suspend(os, i);
            os.ret(r as u32)
        }
        None => os.ret(u32::MAX),
    }),
    ("coreinit", "OSExitThread", |os| {
        let v = os.a(0);
        exit_thread(os, v)
    }),
    ("coreinit", "OSJoinThread", join_thread),
    ("coreinit", "OSDetachThread", |os| {
        let a = os.a(0);
        if let Some(i) = os.any_thread(a) {
            os.threads[i].detached = true;
            let v = os.mem.r8(a + T_ATTR);
            os.mem.w8(a + T_ATTR, v | 8);
            if os.threads[i].state == State::Dead {
                os.mem.w8(a + T_STATE, 0);
                let d = os.mem.r32(a + T_DEALLOC);
                let (k, sp) = (os.core, os.mem.r32(a + T_STACK1));
                os.service(k, d, [a, sp, 0, 0]);
            }
        }
    }),
    ("coreinit", "OSCancelThread", cancel_thread),
    ("coreinit", "OSTestThreadCancel", |os| {
        let a = os.cur_addr();
        if os.mem.r32(a + T_REQUEST) == 2 && os.mem.r32(a + T_CANCEL_STATE) != 0 {
            exit_thread(os, u32::MAX)
        }
    }),
    ("coreinit", "OSSetThreadCancelState", |os| {
        let a = os.cur_addr();
        let o = os.mem.r32(a + T_CANCEL_STATE);
        let v = os.a(0);
        os.mem.w32(a + T_CANCEL_STATE, v);
        os.ret(o)
    }),
    ("coreinit", "OSSetThreadCleanupCallback", |os| {
        let (t, f) = (os.a(0), os.a(1));
        let o = os.mem.r32(t + T_CLEANUP);
        os.mem.w32(t + T_CLEANUP, f);
        os.ret(o)
    }),
    ("coreinit", "OSSetThreadDeallocator", |os| {
        let (t, f) = (os.a(0), os.a(1));
        let o = os.mem.r32(t + T_DEALLOC);
        os.mem.w32(t + T_DEALLOC, f);
        os.ret(o)
    }),
    ("coreinit", "OSGetCurrentThread", |os| {
        let a = os.cur_addr();
        os.ret(a)
    }),
    ("coreinit", "OSGetDefaultThread", |os| {
        let k = os.a(0);
        let v = os.io.default_thread.get(k as usize).copied().unwrap_or(0);
        os.ret(v)
    }),
    ("coreinit", "OSGetThreadPriority", |os| {
        let v = os.mem.r32(os.a(0) + T_BASE_PRIO);
        os.ret(v)
    }),
    ("coreinit", "OSSetThreadPriority", |os| {
        let (a, p) = (os.a(0), os.a(1) as i32);
        if !(0..32).contains(&p) {
            return os.ret(0);
        }
        os.mem.w32(a + T_BASE_PRIO, p as u32);
        if let Some(i) = os.thread(a) {
            set_prio(os, i, p);
        }
        os.ret(1)
    }),
    ("coreinit", "OSGetThreadAffinity", |os| {
        let v = os.mem.r8(os.a(0) + T_ATTR) as u32 & 7;
        os.ret(v)
    }),
    ("coreinit", "OSSetThreadAffinity", |os| {
        let (a, m) = (os.a(0), os.a(1) & 7);
        if m == 0 {
            return os.ret(0);
        }
        let v = os.mem.r8(a + T_ATTR) & !7;
        os.mem.w8(a + T_ATTR, v | m as u8);
        if let Some(i) = os.thread(a) {
            os.threads[i].affinity = m;
            match os.threads[i].state {
                State::Running if os.current[os.core] == Some(i) => os.recheck(),
                State::Running => os.end_slice(),
                _ => os.ready(i),
            }
            // Le fil quitte ce cœur : un autre doit le prendre.
            if os.current[os.core] == Some(i) && m >> os.core & 1 == 0 {
                os.c().stop = true;
            }
        }
        os.ret(1)
    }),
    ("coreinit", "OSGetThreadName", |os| {
        let v = os.mem.r32(os.a(0) + T_NAME);
        os.ret(v)
    }),
    ("coreinit", "OSSetThreadName", |os| os.mem.w32(os.a(0) + T_NAME, os.a(1))),
    ("coreinit", "OSGetThreadSpecific", |os| {
        let v = os.mem.r32(os.cur_addr() + T_SPECIFIC + 4 * (os.a(0) & 15));
        os.ret(v)
    }),
    ("coreinit", "OSSetThreadSpecific", |os| os.mem.w32(os.cur_addr() + T_SPECIFIC + 4 * (os.a(0) & 15), os.a(1))),
    ("coreinit", "OSIsThreadSuspended", |os| {
        let v = os.mem.r32(os.a(0) + T_SUSPEND) as i32 > 0;
        os.ret(v as u32)
    }),
    ("coreinit", "OSIsThreadTerminated", |os| {
        let s = os.mem.r8(os.a(0) + T_STATE);
        os.ret((s == 0 || s == 8) as u32)
    }),
    ("coreinit", "OSSetThreadRunQuantum", ONE),
    ("coreinit", "OSSetThreadStackUsage", ZERO),
    ("coreinit", "OSClearThreadStackUsage", NOP),
    ("coreinit", "OSCheckThreadStackUsage", ZERO),
    ("coreinit", "OSCheckActiveThreads", |os| {
        let n = os.threads.iter().filter(|t| t.state != State::Dead && !t.service).count();
        os.ret(n as u32)
    }),
    ("coreinit", "OSGetActiveThreadLink", |os| {
        let (t, l) = (os.a(0), os.a(1));
        os.mem.w64(l, os.mem.r64(t + 0x38C));
    }),
    ("coreinit", "OSYieldThread", |os| os.yield_thread()),
    ("coreinit", "OSSleepTicks", |os| {
        let n = os.a64(0);
        let at = os.now() + (n as i64).max(0) as u64 * TB_DIV;
        os.block(Wait::Sleep, Some(at))
    }),
    ("coreinit", "OSInitThreadQueue", |os| os.mem.fill(os.a(0), 0, 16)),
    ("coreinit", "OSInitThreadQueueEx", |os| {
        os.mem.fill(os.a(0), 0, 16);
        os.mem.w32(os.a(0) + 8, os.a(1))
    }),
    ("coreinit", "OSSleepThread", |os| {
        let q = os.a(0);
        os.block(Wait::Queue(q), None)
    }),
    ("coreinit", "OSWakeupThread", |os| {
        let q = os.a(0);
        for t in os.waiters(|w| w == Wait::Queue(q)) {
            os.wake(t, None);
        }
    }),
    ("coreinit", "OSGetStackPointer", |os| {
        let v = os.c().s.r[1];
        os.ret(v)
    }),
    // Mutex
    ("coreinit", "OSInitMutex", |os| {
        os.mem.fill(os.a(0), 0, 0x2C);
        os.mem.put(os.a(0), b"mUtX")
    }),
    ("coreinit", "OSInitMutexEx", |os| {
        os.mem.fill(os.a(0), 0, 0x2C);
        os.mem.put(os.a(0), b"mUtX");
        os.mem.w32(os.a(0) + 4, os.a(1))
    }),
    ("coreinit", "OSLockMutex", |os| {
        let m = os.a(0);
        lock(os, m, false)
    }),
    ("coreinit", "OSTryLockMutex", |os| {
        let m = os.a(0);
        try_lock(os, m)
    }),
    ("coreinit", "OSUnlockMutex", |os| {
        let m = os.a(0);
        unlock(os, m, false)
    }),
    ("coreinit", "OSFastMutex_Init", |os| {
        os.mem.fill(os.a(0), 0, 0x2C);
        os.mem.put(os.a(0), b"FMUT");
        os.mem.w32(os.a(0) + 4, os.a(1))
    }),
    ("coreinit", "OSFastMutex_Lock", |os| {
        let m = os.a(0);
        lock(os, m, true)
    }),
    ("coreinit", "OSFastMutex_TryLock", |os| {
        let m = os.a(0);
        try_lock(os, m)
    }),
    ("coreinit", "OSFastMutex_Unlock", |os| {
        let m = os.a(0);
        unlock(os, m, true)
    }),
    ("coreinit", "OSInitCond", |os| {
        os.mem.fill(os.a(0), 0, 0x1C);
        os.mem.put(os.a(0), b"cNdV")
    }),
    ("coreinit", "OSInitCondEx", |os| {
        os.mem.fill(os.a(0), 0, 0x1C);
        os.mem.put(os.a(0), b"cNdV");
        os.mem.w32(os.a(0) + 4, os.a(1))
    }),
    ("coreinit", "OSWaitCond", |os| {
        let (c, m) = (os.a(0), os.a(1));
        cond_wait(os, c, m, false, None)
    }),
    ("coreinit", "OSSignalCond", |os| {
        let c = os.a(0);
        cond_signal(os, c)
    }),
    ("coreinit", "OSFastCond_Init", |os| {
        os.mem.fill(os.a(0), 0, 0x1C);
        os.mem.put(os.a(0), b"FCND");
        os.mem.w32(os.a(0) + 4, os.a(1))
    }),
    ("coreinit", "OSFastCond_Wait", |os| {
        let (c, m) = (os.a(0), os.a(1));
        cond_wait(os, c, m, true, None)
    }),
    ("coreinit", "OSFastCond_Signal", |os| {
        let c = os.a(0);
        cond_signal(os, c)
    }),
    // Événements
    ("coreinit", "OSInitEvent", |os| {
        let (e, v, m) = (os.a(0), os.a(1), os.a(2));
        os.mem.fill(e, 0, 0x24);
        os.mem.put(e, b"eVnT");
        os.mem.w32(e + 0xC, v);
        os.mem.w32(e + 0x20, m)
    }),
    ("coreinit", "OSInitEventEx", |os| {
        let (e, v, m, n) = (os.a(0), os.a(1), os.a(2), os.a(3));
        os.mem.fill(e, 0, 0x24);
        os.mem.put(e, b"eVnT");
        os.mem.w32(e + 4, n);
        os.mem.w32(e + 0xC, v);
        os.mem.w32(e + 0x20, m)
    }),
    ("coreinit", "OSSignalEvent", |os| {
        let e = os.a(0);
        signal_event(os, e, false)
    }),
    ("coreinit", "OSSignalEventAll", |os| {
        let e = os.a(0);
        signal_event(os, e, true)
    }),
    ("coreinit", "OSResetEvent", |os| os.mem.w32(os.a(0) + 0xC, 0)),
    ("coreinit", "OSWaitEvent", |os| {
        let e = os.a(0);
        wait_event(os, e, None)
    }),
    ("coreinit", "OSWaitEventWithTimeout", |os| {
        let (e, n) = (os.a(0), os.a64(2));
        let at = os.now().saturating_add(ns_to_cycles(n));
        wait_event(os, e, Some(at))
    }),
    // Sémaphores
    ("coreinit", "OSInitSemaphore", |os| {
        let (s, n) = (os.a(0), os.a(1));
        os.mem.fill(s, 0, 0x20);
        os.mem.put(s, b"sEmA");
        os.mem.w32(s + 0xC, n)
    }),
    ("coreinit", "OSInitSemaphoreEx", |os| {
        let (s, n, nm) = (os.a(0), os.a(1), os.a(2));
        os.mem.fill(s, 0, 0x20);
        os.mem.put(s, b"sEmA");
        os.mem.w32(s + 4, nm);
        os.mem.w32(s + 0xC, n)
    }),
    ("coreinit", "OSGetSemaphoreCount", |os| {
        let v = os.mem.r32(os.a(0) + 0xC);
        os.ret(v)
    }),
    ("coreinit", "OSWaitSemaphore", |os| {
        let s = os.a(0);
        let n = os.mem.r32(s + 0xC) as i32;
        if n > 0 {
            os.mem.w32(s + 0xC, n as u32 - 1);
            os.ret(n as u32)
        } else {
            os.block(Wait::Sem(s), None)
        }
    }),
    ("coreinit", "OSTryWaitSemaphore", |os| {
        let s = os.a(0);
        let n = os.mem.r32(s + 0xC) as i32;
        if n > 0 {
            os.mem.w32(s + 0xC, n as u32 - 1);
        }
        os.ret(n as u32)
    }),
    ("coreinit", "OSSignalSemaphore", |os| {
        let s = os.a(0);
        let n = os.mem.r32(s + 0xC);
        match os.waiters(|w| w == Wait::Sem(s)).first() {
            Some(&t) => os.wake(t, Some(n + 1)),
            None => os.mem.w32(s + 0xC, n.wrapping_add(1)),
        }
        os.ret(n)
    }),
    // Messages
    ("coreinit", "OSInitMessageQueue", |os| {
        let (q, b, n) = (os.a(0), os.a(1), os.a(2));
        init_queue(os, q, b, n)
    }),
    ("coreinit", "OSInitMessageQueueEx", |os| {
        let (q, b, n, nm) = (os.a(0), os.a(1), os.a(2), os.a(3));
        init_queue(os, q, b, n);
        os.mem.w32(q + 4, nm)
    }),
    ("coreinit", "OSSendMessage", |os| {
        let (q, p, f) = (os.a(0), os.a(1), os.a(2));
        let m = [0, 4, 8, 12].map(|o| os.mem.r32(p + o));
        if send(os, q, m, f) {
            os.ret(1)
        } else if f & 1 != 0 {
            os.block(Wait::Send(q, m, f), None)
        } else {
            os.ret(0)
        }
    }),
    ("coreinit", "OSReceiveMessage", |os| {
        let (q, p, f) = (os.a(0), os.a(1), os.a(2));
        if receive(os, q, p, false) {
            os.ret(1)
        } else if f & 1 != 0 {
            os.block(Wait::Recv(q, p), None)
        } else {
            os.ret(0)
        }
    }),
    ("coreinit", "OSPeekMessage", |os| {
        let (q, p) = (os.a(0), os.a(1));
        let r = receive(os, q, p, true);
        os.ret(r as u32)
    }),
    ("coreinit", "OSGetSystemMessageQueue", |os| {
        let q = os.io.system_queue;
        os.ret(q)
    }),
    ("coreinit", "OSGetDefaultAppIOQueue", |os| {
        let q = os.io.io_queue;
        os.ret(q)
    }),
    // Rendez-vous
    ("coreinit", "OSInitRendezvous", |os| os.mem.fill(os.a(0), 0, 16)),
    ("coreinit", "OSWaitRendezvous", |os| rendezvous(os, None)),
    ("coreinit", "OSWaitRendezvousWithTimeout", |os| {
        let at = os.now().saturating_add(ns_to_cycles(os.a64(2)));
        rendezvous(os, Some(at))
    }),
    // Verrous tournants
    ("coreinit", "OSInitSpinLock", |os| os.mem.fill(os.a(0), 0, 16)),
    ("coreinit", "OSAcquireSpinLock", spin_acquire),
    ("coreinit", "OSTryAcquireSpinLock", |os| {
        let r = spin_try(os);
        os.ret(r as u32)
    }),
    ("coreinit", "OSTryAcquireSpinLockWithTimeout", |os| {
        let r = spin_try(os);
        os.ret(r as u32)
    }),
    ("coreinit", "OSReleaseSpinLock", spin_release),
    ("coreinit", "OSUninterruptibleSpinLock_Acquire", spin_acquire),
    ("coreinit", "OSUninterruptibleSpinLock_TryAcquire", |os| {
        let r = spin_try(os);
        os.ret(r as u32)
    }),
    ("coreinit", "OSUninterruptibleSpinLock_TryAcquireWithTimeout", |os| {
        let r = spin_try(os);
        os.ret(r as u32)
    }),
    ("coreinit", "OSUninterruptibleSpinLock_Release", spin_release),
    // Alarmes
    ("coreinit", "OSInitAlarmQueue", |os| os.mem.fill(os.a(0), 0, 0x24)),
    ("coreinit", "OSInitAlarmQueueEx", |os| os.mem.fill(os.a(0), 0, 0x24)),
    ("coreinit", "OSCreateAlarm", |os| {
        os.mem.fill(os.a(0), 0, 0x58);
        os.mem.put(os.a(0), b"aLrM")
    }),
    ("coreinit", "OSCreateAlarmEx", |os| {
        os.mem.fill(os.a(0), 0, 0x58);
        os.mem.put(os.a(0), b"aLrM");
        os.mem.w32(os.a(0) + 4, os.a(1))
    }),
    ("coreinit", "OSSetAlarm", |os| {
        let (a, t, cb) = (os.a(0), os.a64(2), os.a(4));
        let at = os_time(os).saturating_add(t);
        set_alarm(os, a, at, 0, cb);
        os.ret(1)
    }),
    ("coreinit", "OSSetPeriodicAlarm", |os| {
        let (a, t, p, cb) = (os.a(0), os.a64(2), os.a64(4), os.a(6));
        set_alarm(os, a, t, p, cb);
        os.ret(1)
    }),
    ("coreinit", "OSCancelAlarm", |os| {
        let a = os.a(0);
        let r = cancel_alarm(os, a);
        os.ret(r as u32)
    }),
    ("coreinit", "OSCancelAlarms", |os| {
        let g = os.a(0);
        let l: Vec<u32> = os.alarms.keys().copied().filter(|&a| os.mem.r32(a + 0x10) == g).collect();
        for a in l {
            cancel_alarm(os, a);
        }
    }),
    ("coreinit", "OSWaitAlarm", |os| {
        let a = os.a(0);
        if os.alarms.contains_key(&a) {
            os.block(Wait::Alarm(a), None)
        } else {
            os.ret(0)
        }
    }),
    ("coreinit", "OSSetAlarmTag", |os| os.mem.w32(os.a(0) + 0x10, os.a(1))),
    ("coreinit", "OSSetAlarmUserData", |os| os.mem.w32(os.a(0) + 0x38, os.a(1))),
    ("coreinit", "OSGetAlarmUserData", |os| {
        let v = os.mem.r32(os.a(0) + 0x38);
        os.ret(v)
    }),
    // Temps
    ("coreinit", "OSGetTime", |os| {
        let t = os_time(os);
        os.ret64(t)
    }),
    ("coreinit", "OSGetTick", |os| {
        let t = os_time(os);
        os.ret(t as u32)
    }),
    ("coreinit", "OSGetSystemTime", |os| {
        let t = os.tb();
        os.ret64(t)
    }),
    ("coreinit", "OSGetSystemTick", |os| {
        let t = os.tb();
        os.ret(t as u32)
    }),
    ("coreinit", "OSTicksToCalendarTime", |os| {
        let (t, p) = (os.a64(0), os.a(2));
        to_calendar(os, t, p)
    }),
    ("coreinit", "OSCalendarTimeToTicks", |os| {
        let t = from_calendar(os, os.a(0));
        os.ret64(t)
    }),
    ("coreinit", "OSGetSystemInfo", |os| {
        let p = os.io.system_info;
        os.ret(p)
    }),
    // Cœurs, interruptions
    ("coreinit", "OSGetCoreId", |os| {
        let k = os.core as u32;
        os.ret(k)
    }),
    ("coreinit", "OSGetCoreCount", |os| os.ret(3)),
    ("coreinit", "OSGetMainCoreId", |os| os.ret(1)),
    ("coreinit", "OSIsMainCore", |os| {
        let k = os.core;
        os.ret((k == 1) as u32)
    }),
    ("coreinit", "OSDisableInterrupts", |os| set_ints(os, false)),
    ("coreinit", "OSEnableInterrupts", |os| set_ints(os, true)),
    ("coreinit", "OSRestoreInterrupts", |os| {
        let v = os.a(0) != 0;
        set_ints(os, v)
    }),
    ("coreinit", "OSIsInterruptEnabled", |os| {
        let v = !os.io.ints_off[os.core];
        os.ret(v as u32)
    }),
    ("coreinit", "OSDisableScheduler", |os| set_ints(os, false)),
    ("coreinit", "OSEnableScheduler", |os| set_ints(os, true)),
    // Atomiques
    ("coreinit", "OSCompareAndSwapAtomic", |os| cas(os, false)),
    ("coreinit", "OSCompareAndSwapAtomicEx", |os| cas(os, true)),
    ("coreinit", "OSCompareAndSwapAtomic64", |os| cas64(os, false)),
    ("coreinit", "OSCompareAndSwapAtomicEx64", |os| cas64(os, true)),
    ("coreinit", "OSSwapAtomic", |os| rmw(os, |_, v| v)),
    ("coreinit", "OSAddAtomic", |os| rmw(os, |o, v| o.wrapping_add(v))),
    ("coreinit", "OSAndAtomic", |os| rmw(os, |o, v| o & v)),
    ("coreinit", "OSOrAtomic", |os| rmw(os, |o, v| o | v)),
    ("coreinit", "OSXorAtomic", |os| rmw(os, |o, v| o ^ v)),
    ("coreinit", "OSTestAndSetAtomic", |os| {
        let b = os.a(1) & 31;
        let p = os.a(0);
        let o = os.mem.r32(p);
        os.mem.w32(p, o | 0x8000_0000 >> b);
        os.ret(o << b >> 31)
    }),
    ("coreinit", "OSTestAndClearAtomic", |os| {
        let b = os.a(1) & 31;
        let p = os.a(0);
        let o = os.mem.r32(p);
        os.mem.w32(p, o & !(0x8000_0000 >> b));
        os.ret(o << b >> 31)
    }),
    ("coreinit", "OSGetAtomic64", |os| {
        let v = os.mem.r64(os.a(0));
        os.ret64(v)
    }),
    ("coreinit", "OSSetAtomic64", |os| rmw64(os, |_, v| v)),
    ("coreinit", "OSSwapAtomic64", |os| rmw64(os, |_, v| v)),
    ("coreinit", "OSAddAtomic64", |os| rmw64(os, |o, v| o.wrapping_add(v))),
    ("coreinit", "OSAndAtomic64", |os| rmw64(os, |o, v| o & v)),
    ("coreinit", "OSOrAtomic64", |os| rmw64(os, |o, v| o | v)),
    ("coreinit", "OSXorAtomic64", |os| rmw64(os, |o, v| o ^ v)),
    ("coreinit", "OSTestAndSetAtomic64", |os| {
        let (p, b) = (os.a(0), os.a(1) & 63);
        let o = os.mem.r64(p);
        os.mem.w64(p, o | 1 << b);
        os.ret((o >> b & 1) as u32)
    }),
    ("coreinit", "OSTestAndClearAtomic64", |os| {
        let (p, b) = (os.a(0), os.a(1) & 63);
        let o = os.mem.r64(p);
        os.mem.w64(p, o & !(1 << b));
        os.ret((o >> b & 1) as u32)
    }),
    // Coroutines
    ("coreinit", "OSInitCoroutine", |os| {
        let (p, f, sp) = (os.a(0), os.a(1), os.a(2));
        os.mem.fill(p, 0, 0x180);
        os.mem.w32(p, f);
        os.mem.w32(p + 8, 0x0004_0004);
        os.mem.w32(p + 0xC, (sp & !7) - 16);
        os.mem.w32(p + 0x10, os.c().s.r[2]);
        os.mem.w32(p + 0x14, os.c().s.r[13])
    }),
    ("coreinit", "OSSaveCoroutine", |os| {
        let (p, l) = (os.a(0), os.c().s.lr);
        co_save(os, p, l);
        os.ret(0)
    }),
    ("coreinit", "OSLoadCoroutine", |os| {
        let (p, r) = (os.a(0), os.a(1));
        co_load(os, p, r)
    }),
    ("coreinit", "OSSwitchCoroutine", |os| {
        let (p, q, l) = (os.a(0), os.a(1), os.c().s.lr);
        co_save(os, p, l);
        co_load(os, q, 1)
    }),
    // Cache et mémoire
    ("coreinit", "DCFlushRange", NOP),
    ("coreinit", "DCFlushRangeNoSync", NOP),
    ("coreinit", "DCInvalidateRange", NOP),
    ("coreinit", "DCStoreRange", NOP),
    ("coreinit", "DCStoreRangeNoSync", NOP),
    ("coreinit", "DCTouchRange", NOP),
    ("coreinit", "DCZeroRange", |os| {
        let (a, n) = (os.a(0), os.a(1));
        let e = (a + n + 31) & !31;
        os.mem.fill(a & !31, 0, e - (a & !31))
    }),
    ("coreinit", "ICInvalidateRange", |os| {
        let (a, n) = (os.a(0), os.a(1));
        ic_invalidate(os, a, n)
    }),
    ("coreinit", "OSMemoryBarrier", NOP),
    ("coreinit", "OSBlockMove", |os| {
        let (d, s, n) = (os.a(0), os.a(1), os.a(2));
        os.mem.copy(d, s, n)
    }),
    ("coreinit", "OSBlockSet", |os| {
        let (d, v, n) = (os.a(0), os.a(1), os.a(2));
        os.mem.fill(d, v as u8, n)
    }),
    ("coreinit", "memcpy", |os| {
        let (d, s, n) = (os.a(0), os.a(1), os.a(2));
        os.mem.copy(d, s, n)
    }),
    ("coreinit", "memmove", |os| {
        let (d, s, n) = (os.a(0), os.a(1), os.a(2));
        os.mem.copy(d, s, n)
    }),
    ("coreinit", "memset", |os| {
        let (d, v, n) = (os.a(0), os.a(1), os.a(2));
        os.mem.fill(d, v as u8, n)
    }),
    ("coreinit", "OSEffectiveToPhysical", |os| {
        let a = os.a(0);
        let p = match a >> 28 {
            0..=4 if a >= MEM2 => a + 0x4000_0000,
            0xE => a - FG + 0x1400_0000,
            0xF => a - MEM1,
            _ => a + 0x3000_0000,
        };
        os.ret(p)
    }),
    ("coreinit", "OSIsAddressValid", |os| {
        let v = os.mem.ptr(os.a(0), 1).is_some();
        os.ret(v as u32)
    }),
    ("coreinit", "__OSValidateAddressSpaceRange", |os| {
        let v = os.mem.ptr(os.a(1), os.a(2)).is_some();
        os.ret(v as u32)
    }),
    ("coreinit", "OSGetMemBound", |os| {
        let (k, a, n) = (os.a(0), os.a(1), os.a(2));
        let (x, y) = if k == 1 { (MEM1, MEM1_LEN) } else { (os.ld.data_next, MEM2 + MEM2_LEN - os.ld.data_next) };
        os.mem.w32(a, x);
        os.mem.w32(n, y);
        os.ret(0)
    }),
    ("coreinit", "OSGetForegroundBucket", |os| {
        let (a, n) = (os.a(0), os.a(1));
        if a != 0 {
            os.mem.w32(a, FG);
        }
        if n != 0 {
            os.mem.w32(n, 0x0400_0000);
        }
        os.ret(1)
    }),
    ("coreinit", "OSGetForegroundBucketFreeArea", |os| {
        let (a, n) = (os.a(0), os.a(1));
        if a != 0 {
            os.mem.w32(a, FG);
        }
        if n != 0 {
            os.mem.w32(n, 0x0280_0000);
        }
        os.ret(1)
    }),
    // Polices du système (0 chinois, 1 coréen, 2 standard, 3 taïwanais) : la même police de remplacement.
    ("coreinit", "OSGetSharedData", |os| {
        let (k, p, n) = (os.a(0), os.a(2), os.a(3));
        if k > 3 {
            return os.ret(0);
        }
        if os.io.font.0 == 0 {
            let f = super::font::ttf();
            let a = os.sys_alloc(f.len() as u32, 64);
            os.mem.put(a, &f);
            os.io.font = (a, f.len() as u32);
        }
        os.mem.w32(p, os.io.font.0);
        os.mem.w32(n, os.io.font.1);
        os.ret(1)
    }),
    // Cache verrouillé
    ("coreinit", "LCHardwareIsAvailable", ONE),
    ("coreinit", "LCIsEnabled", ONE),
    ("coreinit", "LCEnableDMA", ONE),
    ("coreinit", "LCDisableDMA", NOP),
    ("coreinit", "LCIsDMAEnabled", ONE),
    ("coreinit", "LCGetMaxSize", |os| os.ret(0x4000)),
    ("coreinit", "LCGetUnallocated", |os| {
        let v = 0x4000 - os.io.lc_used[os.core];
        os.ret(v)
    }),
    ("coreinit", "LCGetAllocatableSize", |os| {
        let v = 0x4000 - os.io.lc_used[os.core];
        os.ret(v)
    }),
    ("coreinit", "LCAlloc", |os| {
        let n = (os.a(0) + 511) & !511;
        let k = os.core;
        if os.io.lc_used[k] + n > 0x4000 {
            return os.ret(0);
        }
        let a = LC + 0x4000 * k as u32 + os.io.lc_used[k];
        os.io.lc_used[k] += n;
        os.ret(a)
    }),
    ("coreinit", "LCDealloc", |os| {
        let a = os.a(0);
        let k = (a.wrapping_sub(LC) / 0x4000).min(2) as usize;
        os.io.lc_used[k] = a.wrapping_sub(LC + 0x4000 * k as u32).min(0x4000);
    }),
    ("coreinit", "LCLoadDMABlocks", |os| {
        let (d, s, n) = (os.a(0), os.a(1), os.a(2));
        os.mem.copy(d, s, if n == 0 { 128 } else { n } * 32)
    }),
    ("coreinit", "LCStoreDMABlocks", |os| {
        let (d, s, n) = (os.a(0), os.a(1), os.a(2));
        os.mem.copy(d, s, if n == 0 { 128 } else { n } * 32)
    }),
    ("coreinit", "LCWaitDMAQueue", NOP),
    ("coreinit", "LCGetDMAQueueLength", ZERO),
    // Texte, fin
    ("coreinit", "OSReport", |os| {
        let s = format(os, os.a(0), Args::regs(os, 1));
        report(os, s)
    }),
    ("coreinit", "OSVReport", |os| {
        let s = format(os, os.a(0), Args::list(os, os.a(1)));
        report(os, s)
    }),
    ("coreinit", "OSConsoleWrite", |os| {
        let b = os.mem.bytes(os.a(0), os.a(1)).to_vec();
        report(os, String::from_utf8_lossy(&b).into_owned())
    }),
    ("coreinit", "COSReport", |os| {
        let s = format(os, os.a(2), Args::regs(os, 3));
        report(os, s)
    }),
    ("coreinit", "__os_snprintf", |os| {
        let (p, n) = (os.a(0), os.a(1));
        let s = format(os, os.a(2), Args::regs(os, 3));
        if n > 0 {
            os.mem.put_str(p, &s, n);
        }
        os.ret(s.len() as u32)
    }),
    ("coreinit", "OSFatal", |os| {
        let s = os.mem.str(os.a(0));
        fatal(os, s)
    }),
    ("coreinit", "OSPanic", |os| {
        let s = format!("{}:{} {}", os.mem.str(os.a(0)), os.a(1), format(os, os.a(2), Args::regs(os, 3)));
        fatal(os, s)
    }),
    ("coreinit", "OSHalt", |os| fatal(os, "OSHalt".into())),
    ("coreinit", "exit", |os| {
        let v = os.a(0);
        os.exited = Some(format!("programme terminé (code {})", v as i32));
        os.end_slice()
    }),
    ("coreinit", "_Exit", |os| {
        let v = os.a(0);
        os.exited = Some(format!("programme terminé (code {})", v as i32));
        os.end_slice()
    }),
    ("coreinit", "__ghs_at_exit", ZERO),
    ("coreinit", "OSSetExceptionCallback", ZERO),
    ("coreinit", "OSSetExceptionCallbackEx", ZERO),
    // Files de tâches
    ("coreinit", "MPInitTaskQ", |os| {
        let (q, b, n) = (os.a(0), os.a(1), os.a(2));
        os.mem.fill(q, 0, 0x50);
        os.mem.w32(q, q);
        os.mem.w32(q + 4, 1);
        os.mem.w32(q + 0x38, b);
        os.mem.w32(q + 0x3C, n)
    }),
    ("coreinit", "MPTermTaskQ", ONE),
    ("coreinit", "MPGetTaskQInfo", |os| {
        let (q, p) = (os.a(0), os.a(1));
        for (d, s) in [(0, 4), (4, 8), (8, 0xC), (0xC, 0x10), (0x10, 0x18)] {
            os.mem.w32(p + d, os.mem.r32(q + s));
        }
        os.ret(1)
    }),
    ("coreinit", "MPStartTaskQ", |os| {
        let q = os.a(0);
        if os.mem.r32(q + 4) & 9 == 0 {
            return os.ret(0);
        }
        os.mem.w32(q + 4, 2);
        os.ret(1)
    }),
    ("coreinit", "MPStopTaskQ", |os| {
        let q = os.a(0);
        let st = if os.mem.r32(q + 0x10) == 0 { 8 } else { 4 };
        os.mem.w32(q + 4, st);
        os.ret(1)
    }),
    ("coreinit", "MPResetTaskQ", |os| {
        let q = os.a(0);
        let n = os.mem.r32(q + 0x30);
        os.mem.w32(q + 4, 1);
        os.mem.w32(q + 8, n);
        os.mem.w32(q + 0xC, n);
        os.mem.w32(q + 0x10, 0);
        os.mem.w32(q + 0x18, 0);
        os.mem.w32(q + 0x24, 0);
        for i in 0..n {
            let t = os.mem.r32(os.mem.r32(q + 0x38) + 4 * i);
            os.mem.w32(t + 8, 2);
        }
        os.ret(1)
    }),
    ("coreinit", "MPEnqueTask", |os| {
        let (q, t) = (os.a(0), os.a(1));
        let (n, max, b) = (os.mem.r32(q + 0x30), os.mem.r32(q + 0x3C), os.mem.r32(q + 0x38));
        if n >= max {
            return os.ret(0);
        }
        os.mem.w32(b + 4 * n, t);
        os.mem.w32(q + 0x30, n + 1);
        for o in [8, 0xC] {
            let v = os.mem.r32(q + o);
            os.mem.w32(q + o, v + 1);
        }
        if os.mem.r32(q + 4) == 0x10 {
            os.mem.w32(q + 4, 2);
        }
        os.mem.w32(t + 4, q);
        os.mem.w32(t + 8, 2);
        os.ret(1)
    }),
    ("coreinit", "MPDequeTask", |os| {
        let q = os.a(0);
        let t = mp_pop(os, q);
        os.ret(t)
    }),
    ("coreinit", "MPDequeTasks", |os| {
        let (q, p, n) = (os.a(0), os.a(1), os.a(2));
        let mut k = 0;
        while k < n {
            let t = mp_pop(os, q);
            if t == 0 {
                break;
            }
            os.mem.w32(p + 4 * k, t);
            k += 1;
        }
        os.ret(k)
    }),
    ("coreinit", "MPWaitTaskQ", |os| {
        let (q, m) = (os.a(0), os.a(1));
        if os.mem.r32(q + 4) & m != 0 {
            os.ret(1)
        } else {
            os.block(Wait::TaskQ(q, m), None)
        }
    }),
    ("coreinit", "MPWaitTaskQWithTimeout", |os| {
        let (q, m, n) = (os.a(0), os.a(1), os.a64(2));
        if os.mem.r32(q + 4) & m != 0 {
            return os.ret(1);
        }
        let at = os.now() + ns_to_cycles(n);
        os.block(Wait::TaskQ(q, m), Some(at))
    }),
    ("coreinit", "MPPrintTaskQStats", ONE),
    ("coreinit", "MPInitTask", |os| {
        let (t, f, a, b) = (os.a(0), os.a(1), os.a(2), os.a(3));
        os.mem.fill(t, 0, 0x2C);
        os.mem.w32(t, t);
        os.mem.w32(t + 8, 1);
        os.mem.w32(t + 0xC, f);
        os.mem.w32(t + 0x10, a);
        os.mem.w32(t + 0x14, b)
    }),
    ("coreinit", "MPTermTask", ONE),
    ("coreinit", "MPGetTaskInfo", |os| {
        let (t, p) = (os.a(0), os.a(1));
        os.mem.w32(p, os.mem.r32(t + 8));
        os.mem.w32(p + 4, os.mem.r32(t + 0x18));
        os.mem.w32(p + 8, os.mem.r32(t + 0x1C));
        os.mem.w64(p + 0xC, os.mem.r64(t + 0x20));
        os.ret(1)
    }),
    ("coreinit", "MPGetTaskUserData", |os| {
        let v = os.mem.r32(os.a(0) + 0x28);
        os.ret(v)
    }),
    ("coreinit", "MPSetTaskUserData", |os| os.mem.w32(os.a(0) + 0x28, os.a(1))),
    ("coreinit", "MPRunTasksFromTaskQ", |os| {
        let (q, n) = (os.a(0), os.a(1));
        mp_run_queue(os, q, n)
    }),
    ("coreinit", "MPRunTask", |os| {
        let t = os.a(0);
        let q = os.mem.r32(t + 4);
        mp_run(os, t, q, Box::new(|os| os.ret(1)))
    }),
];

fn set_ints(os: &mut Os, on: bool) {
    let k = os.core;
    let old = !os.io.ints_off[k];
    os.io.ints_off[k] = !on;
    if on && !old {
        os.recheck();
    }
    os.ret(old as u32)
}

fn rendezvous(os: &mut Os, timeout: Option<u64>) {
    let (r, m) = (os.a(0), os.a(1));
    os.mem.w32(r + 4 * os.core as u32, 1);
    let all = |os: &Os, m: u32| (0..3).all(|k| m >> k & 1 == 0 || os.mem.r32(r + 4 * k) != 0);
    for t in os.waiters(|w| matches!(w, Wait::Rendezvous(x, n) if x == r && all(os, n))) {
        os.wake(t, Some(1));
    }
    if all(os, m) {
        os.ret(1)
    } else {
        os.block(Wait::Rendezvous(r, m), timeout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dates() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(10957), (2000, 1, 1));
        for d in (-1000..60000).step_by(7) {
            let (y, m, dd) = civil(d);
            assert_eq!(days(y, m as i64, dd as i64), d);
        }
        // 29 février 2000.
        assert_eq!(days(2000, 2, 29) + 1, days(2000, 3, 1));
        assert_eq!(exp_form(12345.678, 3, false), "1.235e+04");
    }
}
