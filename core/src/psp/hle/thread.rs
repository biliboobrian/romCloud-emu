//! Fils d'exécution : création, ordonnanceur, attentes, rappels (callbacks).
use super::*;

pub const RUNNING: u32 = 1;
pub const READY: u32 = 2;
pub const WAIT: u32 = 4;
pub const SUSPEND: u32 = 8;
pub const DORMANT: u32 = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum W {
    None,
    Sleep,
    Delay,
    ThreadEnd,
    Sema,
    Evf,
    Mbx,
    PipeSend,
    PipeRecv,
    Mutex,
    LwMutex,
    Fpl,
    Vpl,
    Tls,
    Vblank,
    GeList,
    GeDraw,
    Audio,
    Ctrl,
    Io,
    Umd,
    Module,
    Media,
}

impl W {
    /// Genre d'attente vu par les programmes.
    pub fn code(self) -> u32 {
        match self {
            W::None => 0,
            W::Sleep => 1,
            W::Delay => 2,
            W::Sema => 3,
            W::Evf => 4,
            W::Mbx => 5,
            W::Vpl => 6,
            W::Fpl | W::Tls => 7,
            W::PipeSend | W::PipeRecv => 8,
            W::ThreadEnd => 9,
            W::Audio => 10,
            W::Mutex => 13,
            W::LwMutex => 14,
            W::Umd => 11,
            _ => 4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Wait {
    pub kind: W,
    pub id: u32,
    pub d: [u32; 4],
    pub tptr: u32,
    /// Échéance en cycles (0 : aucune).
    pub deadline: u64,
    pub cb: bool,
    pub seq: u64,
    pub active: bool,
    pub expired: bool,
    /// Issue survenue pendant un rappel (objet supprimé, attente annulée).
    pub result: Option<u32>,
}

impl Wait {
    pub fn none() -> Wait {
        Wait { kind: W::None, id: 0, d: [0; 4], tptr: 0, deadline: 0, cb: false, seq: 0, active: false, expired: false, result: None }
    }
}

/// Appel d'un rappel : état du fil à reprendre ensuite.
pub struct CbFrame {
    pub regs: Regs,
    pub wait: Wait,
    /// Demandé par sceKernelCheckCallback : le fil continue.
    pub check: bool,
    pub cb: u32,
    /// Suite d'un appel fait par une fonction du noyau (valeur rendue, argument).
    pub post: Option<(fn(&mut Psp, u32, u32), u32)>,
}

pub struct Thread {
    pub id: u32,
    pub name: String,
    pub entry: u32,
    pub gp: u32,
    pub init_prio: u32,
    pub prio: u32,
    pub status: u32,
    pub attr: u32,
    pub stack: u32,
    pub stack_size: u32,
    pub wait: Wait,
    pub regs: Regs,
    pub exit_status: u32,
    pub wakeups: u32,
    pub frames: Vec<CbFrame>,
    pub run_cycles: u64,
    pub intr_preempt: u32,
    pub thread_preempt: u32,
    pub releases: u32,
    pub module: u32,
    pub k0: u32,
    /// Prêt seulement pour exécuter un rappel ; son attente continue ensuite.
    pub cb_ready: bool,
    /// Piles étendues : (sp, ra, pile, taille) à reprendre.
    pub ext: Vec<(Regs, u32, u32)>,
}

impl Psp {
    pub fn create_thread(&mut self, name: &str, entry: u32, prio: u32, stack: u32, attr: u32, gp: u32) -> Result<u32, u32> {
        let size = stack.saturating_add(0xFF) & !0xFF;
        let place = if attr & 0x40_0000 != 0 { Where::Low } else { Where::High };
        let st = if size >= 0x0200_0000 { None } else { self.k.user.alloc(size, 256, place, &format!("stack/{name}")) };
        let Some(st) = st else { return Err(err::NO_MEMORY) };
        if attr & 0x10_0000 == 0 {
            self.mem.slice(st, size).fill(0xFF);
        }
        let id = self.next_uid;
        let t = Thread {
            id,
            name: name.chars().take(31).collect(),
            entry,
            gp,
            init_prio: prio,
            prio,
            status: DORMANT,
            attr,
            stack: st,
            stack_size: size,
            wait: Wait::none(),
            regs: Regs::new(),
            exit_status: err::DORMANT,
            wakeups: 0,
            frames: Vec::new(),
            run_cycles: 0,
            intr_preempt: 0,
            thread_preempt: 0,
            releases: 0,
            module: self.k.main_module,
            k0: 0,
            cb_ready: false,
            ext: Vec::new(),
        };
        self.mem.w32(st, id);
        Ok(self.new_obj(Obj::Thread(Box::new(t))))
    }

    /// Prépare le fil et le rend prêt ; `args` copiés sur sa pile.
    pub fn start_thread_raw(&mut self, id: u32, args: &[u8]) {
        let (mem, Some(t)) = (self.mem, self.thread_mut(id)) else { return };
        let mut r = Regs::new();
        r.r = [0xDEAD_BEEF; 32];
        r.r[0] = 0;
        r.f = [0x7F80_0001; 32];
        r.hi = 0xDEAD_BEEF;
        r.lo = 0xDEAD_BEEF;
        if t.attr & 0x10_0000 == 0 {
            mem.slice(t.stack, t.stack_size).fill(0xFF);
        }
        let top = t.stack + t.stack_size;
        let k0 = top - 256;
        mem.slice(k0, 256).fill(0);
        mem.w32(k0 + 0xC0, id);
        mem.w32(k0 + 0xC8, t.stack);
        mem.w32(k0 + 0xF8, u32::MAX);
        mem.w32(k0 + 0xFC, u32::MAX);
        mem.w32(t.stack, id);
        let mut sp = k0;
        if !args.is_empty() {
            sp -= (args.len() as u32 + 15) & !15;
            mem.write(sp, args);
            r.r[4] = args.len() as u32;
            r.r[5] = sp;
        } else {
            r.r[4] = 0;
            r.r[5] = 0;
        }
        sp -= 64;
        mem.slice(sp, 64).fill(0);
        r.r[26] = k0;
        r.r[28] = t.gp;
        r.r[29] = sp;
        r.r[30] = sp;
        r.r[31] = RET_THREAD;
        r.pc = t.entry;
        t.k0 = k0;
        t.regs = r;
        t.prio = t.init_prio;
        t.wakeups = 0;
        t.exit_status = err::NOT_DORMANT;
        t.status = READY;
        t.wait = Wait::none();
        t.frames.clear();
        let p = t.prio as usize & 127;
        self.ready[p].push_back(id);
        self.resched = true;
    }

    pub fn make_ready(&mut self, id: u32, front: bool) {
        let Some(t) = self.thread_mut(id) else { return };
        if t.status & SUSPEND != 0 {
            t.status = SUSPEND;
            return;
        }
        t.status = READY;
        let p = t.prio as usize & 127;
        if front {
            self.ready[p].push_front(id);
        } else {
            self.ready[p].push_back(id);
        }
    }
    fn unready(&mut self, id: u32) {
        for q in self.ready.iter_mut() {
            q.retain(|&x| x != id);
        }
    }

    /// Choisit le fil à exécuter.
    pub fn schedule_threads(&mut self) {
        let best = self.ready.iter().position(|q| !q.is_empty());
        let running = self.cur != 0 && self.thread(self.cur).is_some_and(|t| t.status == RUNNING);
        if running {
            let Some(b) = best else { return };
            if !self.dispatch || !self.intr_enabled {
                return;
            }
            let cp = self.thread(self.cur).unwrap().prio as usize;
            if b >= cp {
                return;
            }
            let c = self.cur;
            self.save_cur();
            self.thread_mut(c).unwrap().thread_preempt += 1;
            self.make_ready(c, true);
        } else if self.cur != 0 {
            self.save_cur();
        }
        self.cur = 0;
        let Some(b) = best else { return };
        let id = self.ready[b].pop_front().unwrap();
        let Some(Obj::Thread(t)) = self.objs.get_mut(&id) else { return };
        t.status = RUNNING;
        self.cur = id;
        self.e.cpu.s.clone_from(&t.regs);
        self.e.cpu.s.ll = 0;
        if std::mem::take(&mut t.cb_ready) {
            if self.has_callback(id) {
                self.run_callback(id, false);
            } else {
                // Rappel annulé entre-temps : l'attente reprend.
                self.thread_mut(id).unwrap().status = WAIT;
            }
        }
    }
    fn save_cur(&mut self) {
        let c = self.cur;
        if let Some(Obj::Thread(t)) = self.objs.get_mut(&c) {
            t.regs.clone_from(&self.e.cpu.s);
        }
    }

    /// Valeur rendue à un fil (son appel système en cours).
    pub fn set_ret(&mut self, id: u32, v: u32) {
        if id == self.cur {
            match &mut self.in_intr {
                Some(f) => f.regs.r[2] = v,
                None => self.e.cpu.s.r[2] = v,
            }
        } else if let Some(t) = self.thread_mut(id) {
            t.regs.r[2] = v;
        }
    }

    /// L'appelant peut-il attendre ? Sinon l'erreur est posée.
    pub fn can_wait(&mut self) -> bool {
        if self.in_intr.is_some() {
            self.ret(err::ILLEGAL_CONTEXT);
            return false;
        }
        if !self.dispatch || !self.intr_enabled {
            self.ret(err::CAN_NOT_WAIT);
            return false;
        }
        true
    }

    /// Met le fil courant en attente. `tptr` : délai en microsecondes lu (et reste écrit) à cette adresse.
    pub fn wait(&mut self, kind: W, id: u32, d: [u32; 4], tptr: u32, cb: bool) {
        let th = self.cur;
        self.k.wait_seq += 1;
        let seq = self.k.wait_seq;
        let mut deadline = 0;
        if tptr != 0 && self.mem.valid(tptr) {
            let us = (self.mem.r32(tptr) as u64).max(20);
            deadline = self.schedule_us(us, Ev::Wake(th, seq));
        }
        let Some(t) = self.thread_mut(th) else { return };
        t.wait = Wait { kind, id, d, tptr, deadline, cb, seq, active: true, expired: false, result: None };
        t.status = WAIT | t.status & SUSPEND;
        self.resched = true;
        if cb && self.has_callback(th) {
            self.run_callback(th, false);
        }
    }
    /// Attente d'une durée (en microsecondes).
    pub fn wait_us(&mut self, kind: W, us: u64, cb: bool) {
        let th = self.cur;
        self.k.wait_seq += 1;
        let seq = self.k.wait_seq;
        let deadline = self.schedule_us(us, Ev::Wake(th, seq));
        let Some(t) = self.thread_mut(th) else { return };
        t.wait = Wait { kind, id: 0, d: [0; 4], tptr: 0, deadline, cb, seq, active: true, expired: false, result: None };
        t.status = WAIT | t.status & SUSPEND;
        self.resched = true;
        if cb && self.has_callback(th) {
            self.run_callback(th, false);
        }
    }

    /// Appel qui dure `us` microsecondes : les autres fils s'exécutent pendant ce temps.
    pub fn busy(&mut self, us: u64) {
        if self.in_intr.is_some() || !self.dispatch || !self.intr_enabled {
            return self.eat_us(us);
        }
        let v = self.e.cpu.s.r[2];
        self.wait_us(W::Media, us, false);
        let th = self.cur;
        if let Some(t) = self.thread_mut(th) {
            t.wait.d[0] = v;
        }
    }

    /// Fils en attente de (genre, objet), dans l'ordre d'arrivée, ou par priorité.
    pub fn waiters(&self, kind: W, id: u32, by_prio: bool) -> Vec<u32> {
        let mut v: Vec<(u32, u64, u32)> = self
            .objs
            .values()
            .filter_map(|o| match o {
                Obj::Thread(t) if t.wait.active && t.wait.kind == kind && t.wait.id == id => Some((if by_prio { t.prio } else { 0 }, t.wait.seq, t.id)),
                _ => None,
            })
            .collect();
        v.sort();
        v.into_iter().map(|x| x.2).collect()
    }
    pub fn count_waiters(&self, kind: W, id: u32) -> u32 {
        self.waiters(kind, id, false).len() as u32
    }

    /// Fin d'attente normale ; le reste du délai est écrit.
    pub fn wake(&mut self, id: u32, v: u32) {
        let now = self.cycles;
        let (mem, mhz) = (self.mem, self.mhz);
        let Some(t) = self.thread_mut(id) else { return };
        if !t.wait.active {
            return;
        }
        t.wait.active = false;
        if t.cb_ready {
            t.cb_ready = false;
            self.unready(id);
        }
        let Some(t) = self.thread_mut(id) else { return };
        if t.wait.tptr != 0 && t.wait.deadline != 0 {
            mem.w32(t.wait.tptr, (t.wait.deadline.saturating_sub(now) / mhz) as u32);
        }
        self.set_ret(id, v);
        self.make_ready(id, false);
        self.resched = true;
    }

    pub fn wake_timeout(&mut self, id: u32, seq: u64) {
        let mem = self.mem;
        let Some(t) = self.thread_mut(id) else { return };
        if !t.wait.active || t.wait.seq != seq {
            for f in t.frames.iter_mut() {
                if f.wait.seq == seq {
                    f.wait.expired = true;
                }
            }
            return;
        }
        let w = t.wait.clone();
        t.wait.active = false;
        if std::mem::take(&mut t.cb_ready) {
            self.unready(id);
        }
        if w.tptr != 0 {
            mem.w32(w.tptr, 0);
        }
        let v = match w.kind {
            W::Delay | W::Io | W::Ctrl | W::Module | W::Audio | W::GeList | W::GeDraw => w.d[0],
            W::Media => w.d[0],
            _ => err::WAIT_TIMEOUT,
        };
        self.set_ret(id, v);
        self.make_ready(id, false);
        self.resched = true;
        self.on_wait_end(&w, id);
    }

    /// L'objet attendu peut avoir changé : ses files sont revues.
    pub fn poke(&mut self, kind: W, id: u32) {
        match kind {
            W::Sema => self.sema_process(id),
            W::Evf => self.evf_process(id),
            W::Mbx => self.mbx_process(id),
            W::PipeSend | W::PipeRecv => self.pipe_process(id),
            W::Mutex => self.mutex_process(id),
            W::LwMutex => self.lwmutex_process(id),
            W::Fpl => self.fpl_process(id),
            W::Vpl => self.vpl_process(id),
            W::Tls => self.tls_process(id),
            W::ThreadEnd => {
                let st = match self.thread(id) {
                    Some(t) if t.status == DORMANT => t.exit_status,
                    Some(_) => return,
                    None => err::WAIT_DELETE,
                };
                for th in self.waiters(W::ThreadEnd, id, false) {
                    self.wake(th, st);
                }
            }
            W::Umd => self.umd_process(),
            W::Io => self.io_process(id),
            W::GeList | W::GeDraw => self.ge_process(),
            _ => {}
        }
    }

    // --- Rappels ---

    pub fn pending_callback(&self, th: u32) -> Option<u32> {
        let mut l: Vec<u32> = self.objs.iter().filter_map(|(&id, o)| matches!(o, Obj::Callback(c) if c.thread == th && c.count > 0).then_some(id)).collect();
        l.sort();
        l.first().copied()
    }
    pub fn has_callback(&self, th: u32) -> bool {
        self.pending_callback(th).is_some()
    }

    /// Prépare l'appel du premier rappel en attente du fil.
    pub fn run_callback(&mut self, th: u32, check: bool) {
        let Some(cid) = self.pending_callback(th) else { return };
        let Some(Obj::Callback(c)) = self.objs.get_mut(&cid) else { return };
        let (func, common, count, arg) = (c.func, c.common, c.count, c.arg);
        c.count = 0;
        c.arg = 0;
        let live = th == self.cur && self.in_intr.is_none();
        let regs = if live {
            self.e.cpu.s.clone()
        } else if th == self.cur {
            self.in_intr.as_ref().unwrap().regs.clone()
        } else {
            self.thread(th).unwrap().regs.clone()
        };
        let mut n = regs.clone();
        n.r[4] = count;
        n.r[5] = arg;
        n.r[6] = common;
        n.r[31] = RET_CB;
        n.r[29] = (n.r[29] - 64) & !15;
        n.pc = func;
        if let Some(Obj::Callback(c)) = self.objs.get(&cid) {
            n.r[28] = c.gp;
        }
        let cur = self.cur;
        let t = self.thread_mut(th).unwrap();
        let wait = t.wait.clone();
        t.wait.active = false;
        t.frames.push(CbFrame { regs, wait, check, cb: cid, post: None });
        let was_wait = t.status & WAIT != 0;
        if live {
            self.e.cpu.s = n;
            self.thread_mut(th).unwrap().status = RUNNING;
        } else {
            if th == cur {
                self.in_intr.as_mut().unwrap().regs = n;
            } else {
                t.regs = n;
            }
            if was_wait {
                self.make_ready(th, false);
            }
        }
        self.resched = true;
    }

    /// Appelle une fonction du programme sur le fil courant, puis `post` avec la valeur rendue.
    pub fn call_guest(&mut self, entry: u32, args: [u32; 4], post: fn(&mut Psp, u32, u32), arg: u32) {
        let th = self.cur;
        let regs = self.e.cpu.s.clone();
        let Some(t) = self.thread_mut(th) else { return };
        t.frames.push(CbFrame { regs, wait: Wait::none(), check: false, cb: 0, post: Some((post, arg)) });
        let s = &mut self.e.cpu.s;
        s.r[4..8].copy_from_slice(&args);
        s.r[29] = (s.r[29] - 64) & !15;
        s.r[31] = RET_CB;
        s.pc = entry;
    }

    pub fn end_callback(&mut self) {
        let th = self.cur;
        let v0 = self.e.cpu.s.r[2];
        let Some(f) = self.thread_mut(th).and_then(|t| t.frames.pop()) else { return };
        if v0 != 0 && f.post.is_none() {
            self.objs.remove(&f.cb);
        }
        self.e.cpu.s = f.regs;
        if let Some((post, arg)) = f.post {
            return post(self, v0, arg);
        }
        if self.has_callback(th) {
            let t = self.thread_mut(th).unwrap();
            t.wait = f.wait;
            if !f.check {
                t.status = WAIT;
            }
            self.run_callback(th, f.check);
            return;
        }
        if f.check {
            self.ret(1);
            return;
        }
        if f.wait.kind == W::None {
            // Appel qui n'attendait pas : le fil continue avec sa valeur.
            self.thread_mut(th).unwrap().wait = Wait::none();
            return;
        }
        let expired = f.wait.expired || (f.wait.deadline != 0 && f.wait.deadline <= self.cycles);
        let (kind, id, seq) = (f.wait.kind, f.wait.id, f.wait.seq);
        let t = self.thread_mut(th).unwrap();
        t.wait = f.wait;
        t.wait.active = true;
        t.status = WAIT;
        let slept = kind == W::Sleep && t.wakeups > 0;
        if slept {
            t.wakeups -= 1;
        }
        self.resched = true;
        if slept {
            self.wake(th, 0);
            return;
        }
        if let Some(v) = self.thread_mut(th).and_then(|t| t.wait.result.take()) {
            return self.wake(th, v);
        }
        self.poke(kind, id);
        if expired && self.thread(th).is_some_and(|t| t.wait.active) {
            self.wake_timeout(th, seq);
        }
    }

    /// Rappel notifié : exécuté tout de suite si son fil attend en acceptant les rappels.
    pub fn notify_callback(&mut self, id: u32, arg: u32) {
        let Some(Obj::Callback(c)) = self.objs.get_mut(&id) else { return };
        c.count += 1;
        c.arg = arg;
        let th = c.thread;
        if self.thread(th).is_some_and(|t| t.wait.active && t.wait.cb && t.status & WAIT != 0) {
            // Le rappel n'est préparé que lorsque le fil obtient le processeur.
            if let Some(t) = self.thread_mut(th) {
                t.cb_ready = true;
            }
            self.make_ready(th, false);
            self.resched = true;
        }
    }

    // --- Fin d'un fil ---

    pub fn exit_thread(&mut self, status: u32, delete: bool) {
        let th = self.cur;
        // Retour d'une fonction exécutée sur une pile étendue.
        if let Some(t) = self.thread_mut(th) {
            if !t.ext.is_empty() && !delete {
                let (mut r, st, _) = t.ext.pop().unwrap();
                r.r[2] = status;
                self.k.user.free(st);
                self.e.cpu.s = r;
                return;
            }
        }
        self.end_thread(th, status);
        if delete {
            self.delete_thread(th);
        }
        self.resched = true;
    }
    pub fn end_thread(&mut self, th: u32, status: u32) {
        self.unready(th);
        let Some(t) = self.thread_mut(th) else { return };
        t.status = DORMANT;
        t.exit_status = status;
        let w = t.wait.clone();
        t.wait = Wait::none();
        t.frames.clear();
        t.ext.clear();
        for id in self.waiters(W::ThreadEnd, th, false) {
            self.wake(id, status);
        }
        self.mutex_release_all(th);
        if w.active {
            self.on_wait_end(&w, th);
        }
    }
    pub fn delete_thread(&mut self, th: u32) {
        let Some(t) = self.thread(th) else { return };
        let st = t.stack;
        self.k.user.free(st);
        self.objs.remove(&th);
        for id in self.waiters(W::ThreadEnd, th, false) {
            self.wake(id, err::WAIT_DELETE);
        }
        let cbs: Vec<u32> = self.objs.iter().filter_map(|(&i, o)| matches!(o, Obj::Callback(c) if c.thread == th).then_some(i)).collect();
        for c in cbs {
            self.objs.remove(&c);
        }
        self.tls_thread_gone(th);
    }
    fn target(&self, id: u32) -> Result<u32, u32> {
        match self.thread(id) {
            Some(_) => Ok(id),
            None => Err(err::UNKNOWN_THID),
        }
    }
}

/// Place d'un enregistrement rendu au programme : copié sur la taille demandée.
pub fn put_struct(p: &mut Psp, addr: u32, data: &[u8]) {
    let size = p.mem.r32(addr) as usize;
    let n = size.min(data.len());
    p.mem.write(addr, &data[..n]);
}

/// Construit un enregistrement champ par champ.
pub struct Rec(pub Vec<u8>);
impl Rec {
    pub fn new(size: u32) -> Rec {
        Rec(size.to_le_bytes().to_vec())
    }
    pub fn u(mut self, v: u32) -> Rec {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn d(mut self, v: u64) -> Rec {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn name(mut self, s: &str) -> Rec {
        let mut b = [0u8; 32];
        for (i, c) in s.bytes().take(31).enumerate() {
            b[i] = c;
        }
        self.0.extend_from_slice(&b);
        self
    }
}

fn create(p: &mut Psp) {
    let (name, entry, prio, stack, attr) = (p.a(0), p.a(1), p.a(2), p.a(3), p.a(4));
    let Some(name) = p.mem.cstr(name) else { return p.ret(err::ERROR) };
    if p.in_intr.is_some() {
        return p.ret(err::ILLEGAL_CONTEXT);
    }
    if attr & 0x070F_9F00 != 0 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    if stack < 0x200 {
        return p.ret(err::ILLEGAL_STACK);
    }
    if !(8..=0x77).contains(&prio) {
        return p.ret(err::ILLEGAL_PRIORITY);
    }
    if entry != 0 && !p.mem.valid(entry) {
        return p.ret(err::ILLEGAL_ADDR);
    }
    let gp = p.gp();
    let a = attr & 0x0070_6000 | 0x8000_00FF;
    let r = p.create_thread(&name, entry, prio, stack, a, gp);
    if r.is_ok() {
        p.eat(32000 / 5);
    }
    p.ret(r.unwrap_or_else(|e| e));
}

fn start(p: &mut Psp) {
    let (id, len, argp) = (p.a(0), p.a(1), p.a(2));
    if id == 0 {
        return p.ret(err::ILLEGAL_THID);
    }
    if (len as i32) < 0 || argp >> 31 != 0 {
        return p.ret(err::ILLEGAL_ADDR);
    }
    let st = match p.thread(id) {
        Some(t) => t.status,
        None => return p.ret(err::UNKNOWN_THID),
    };
    if st != DORMANT {
        return p.ret(err::NOT_DORMANT);
    }
    let args = if argp != 0 && len != 0 { p.mem.slice(argp, len).to_vec() } else { Vec::new() };
    p.ret(0);
    p.start_thread_raw(id, &args);
    if argp == 0 && len != 0 {
        if let Some(t) = p.thread_mut(id) {
            t.regs.r[4] = 0;
        }
    }
    p.eat(1000);
}

fn exit(p: &mut Psp) {
    let s = p.a(0);
    if p.in_intr.is_some() {
        return p.ret(err::ILLEGAL_CONTEXT);
    }
    let s = if (s as i32) < 0 { err::ILLEGAL_ARGUMENT } else { s };
    let th = p.cur;
    if let Some(t) = p.thread_mut(th) {
        t.ext.clear();
    }
    p.exit_thread(s, false);
}
fn exit_delete(p: &mut Psp) {
    let s = p.a(0);
    let s = if (s as i32) < 0 { err::ILLEGAL_ARGUMENT } else { s };
    p.exit_thread(s, true);
}
/// _sceKernelExitThread : code rendu par le fil, sans contrôle.
fn exit_raw(p: &mut Psp) {
    let s = p.a(0);
    p.exit_thread(s, false);
}

fn delete(p: &mut Psp) {
    let id = p.a(0);
    if id == 0 || id == p.cur {
        return p.ret(if id == 0 { err::ILLEGAL_THID } else { err::NOT_DORMANT });
    }
    match p.thread(id) {
        None => p.ret(err::UNKNOWN_THID),
        Some(t) if t.status != DORMANT => p.ret(err::NOT_DORMANT),
        _ => {
            p.delete_thread(id);
            p.ret(0);
        }
    }
}
fn terminate(p: &mut Psp) {
    let id = p.a(0);
    if id == 0 || id == p.cur {
        return p.ret(err::ILLEGAL_THID);
    }
    match p.thread(id) {
        None => p.ret(err::UNKNOWN_THID),
        Some(t) if t.status == DORMANT => p.ret(err::DORMANT),
        _ => {
            p.ret(0);
            p.end_thread(id, err::THREAD_TERMINATED);
        }
    }
}
fn terminate_delete(p: &mut Psp) {
    let id = p.a(0);
    if id == 0 || id == p.cur {
        return p.ret(err::ILLEGAL_THID);
    }
    match p.thread(id) {
        None => p.ret(err::UNKNOWN_THID),
        Some(_) => {
            p.ret(0);
            p.end_thread(id, err::THREAD_TERMINATED);
            p.delete_thread(id);
        }
    }
}

fn wait_end(p: &mut Psp, cb: bool) {
    let (id, t) = (p.a(0), p.a(1));
    if id == 0 || id == p.cur {
        return p.ret(err::ILLEGAL_THID);
    }
    if p.in_intr.is_some() {
        return p.ret(err::ILLEGAL_CONTEXT);
    }
    if !p.dispatch || !p.intr_enabled {
        return p.ret(err::CAN_NOT_WAIT);
    }
    match p.thread(id) {
        None => p.ret(err::UNKNOWN_THID),
        Some(x) if x.status == DORMANT => {
            let s = x.exit_status;
            p.ret(s);
            if cb {
                after_cb(p);
            }
        }
        _ => p.wait(W::ThreadEnd, id, [0; 4], t, cb),
    }
}
/// Appel « CB » qui n'attend pas : les rappels en attente passent quand même.
pub fn after_cb(p: &mut Psp) {
    let th = p.cur;
    if p.in_intr.is_none() && p.has_callback(th) {
        p.run_callback(th, true);
        // La valeur rendue est celle de l'appel, pas celle de CheckCallback.
        let v = p.thread(th).and_then(|t| t.frames.last()).map(|f| f.regs.r[2]);
        if let (Some(_), Some(t)) = (v, p.thread_mut(th)) {
            if let Some(f) = t.frames.last_mut() {
                f.check = false;
                f.wait = Wait::none();
                f.wait.kind = W::None;
                f.wait.seq = u64::MAX;
                f.wait.expired = false;
            }
        }
    }
}

fn sleep(p: &mut Psp, cb: bool) {
    let th = p.cur;
    if !p.can_wait() {
        return;
    }
    p.ret(0);
    let t = p.thread_mut(th).unwrap();
    if t.wakeups > 0 {
        t.wakeups -= 1;
        if cb {
            after_cb(p);
        }
        return;
    }
    p.wait(W::Sleep, 0, [0; 4], 0, cb);
}
fn wakeup(p: &mut Psp) {
    let id = p.a(0);
    let id = if id == 0 { p.cur } else { id };
    if id == p.cur && p.a(0) != 0 || p.a(0) == 0 {
        return p.ret(err::ILLEGAL_THID);
    }
    let Some(t) = p.thread_mut(id) else { return p.ret(err::UNKNOWN_THID) };
    if t.status == DORMANT {
        return p.ret(err::DORMANT);
    }
    let sleeping = t.wait.active && t.wait.kind == W::Sleep;
    if sleeping {
        p.ret(0);
        p.wake(id, 0);
    } else {
        t.wakeups += 1;
        p.ret(0);
    }
}
fn cancel_wakeup(p: &mut Psp) {
    let id = if p.a(0) == 0 { p.cur } else { p.a(0) };
    let Some(t) = p.thread_mut(id) else { return p.ret(err::UNKNOWN_THID) };
    let n = t.wakeups;
    t.wakeups = 0;
    p.ret(n);
}
fn delay_us(us: u64) -> u64 {
    us.clamp(200, 1 << 50) + 22
}
fn delay(p: &mut Psp, us: u64, cb: bool) {
    if !p.can_wait() {
        return;
    }
    p.ret(0);
    if us == 0 && !cb {
        p.eat_us(2);
        return;
    }
    p.wait_us(W::Delay, delay_us(us), cb);
}

fn suspend(p: &mut Psp) {
    let id = p.a(0);
    if id == 0 || id == p.cur {
        return p.ret(err::ILLEGAL_THID);
    }
    let Some(t) = p.thread_mut(id) else { return p.ret(err::UNKNOWN_THID) };
    if t.status == DORMANT {
        return p.ret(err::DORMANT);
    }
    if t.status & SUSPEND != 0 {
        return p.ret(err::SUSPEND);
    }
    if t.status == READY {
        t.status = SUSPEND;
        p.unready(id);
    } else {
        t.status |= SUSPEND;
    }
    p.ret(0);
}
fn resume(p: &mut Psp) {
    let id = p.a(0);
    if id == 0 || id == p.cur {
        return p.ret(err::ILLEGAL_THID);
    }
    let Some(t) = p.thread_mut(id) else { return p.ret(err::UNKNOWN_THID) };
    if t.status & SUSPEND == 0 {
        return p.ret(err::NOT_SUSPEND);
    }
    t.status &= !SUSPEND;
    p.ret(0);
    if p.thread(id).unwrap().status & WAIT == 0 {
        p.make_ready(id, false);
    }
}
fn release_wait(p: &mut Psp) {
    let id = p.a(0);
    if id == 0 || id == p.cur {
        return p.ret(err::ILLEGAL_THID);
    }
    let Some(t) = p.thread_mut(id) else { return p.ret(err::UNKNOWN_THID) };
    if !t.wait.active {
        return p.ret(err::NOT_WAIT);
    }
    t.releases += 1;
    p.ret(0);
    let w = p.thread(id).unwrap().wait.clone();
    p.wake(id, err::RELEASE_WAIT);
    p.on_wait_end(&w, id);
}
fn change_prio(p: &mut Psp) {
    let (id, prio) = (p.a(0), p.a(1));
    let id = if id == 0 { p.cur } else { id };
    let prio = if prio == 0 { p.thread(p.cur).map(|t| t.prio).unwrap_or(0x20) } else { prio };
    let Some(t) = p.thread_mut(id) else { return p.ret(err::UNKNOWN_THID) };
    if t.status == DORMANT {
        return p.ret(err::DORMANT);
    }
    if !(8..=0x77).contains(&prio) {
        return p.ret(err::ILLEGAL_PRIORITY);
    }
    let st = t.status;
    let old = t.prio;
    p.ret(0);
    if st == READY {
        p.unready(id);
        p.thread_mut(id).unwrap().prio = prio;
        p.make_ready(id, false);
    } else {
        p.thread_mut(id).unwrap().prio = prio;
        // Le fil courant repasse derrière ceux de sa nouvelle priorité.
        let _ = old;
        if st == RUNNING && p.in_intr.is_none() {
            p.save_cur();
            p.make_ready(id, false);
        }
    }
    p.resched = true;
}
fn rotate(p: &mut Psp) {
    let prio = p.a(0);
    let cur_prio = p.thread(p.cur).map(|t| t.prio).unwrap_or(0x20);
    let prio = if prio == 0 { cur_prio } else { prio };
    if !(8..=0x77).contains(&prio) {
        return p.ret(err::ILLEGAL_PRIORITY);
    }
    p.ret(0);
    if prio == cur_prio && p.in_intr.is_none() {
        if !p.ready[prio as usize].is_empty() {
            let c = p.cur;
            p.save_cur();
            p.make_ready(c, false);
        }
    } else if let Some(x) = p.ready[prio as usize].pop_front() {
        p.ready[prio as usize].push_back(x);
    }
    p.resched = true;
}

fn get_id(p: &mut Psp) {
    let v = if p.in_intr.is_some() { err::ILLEGAL_CONTEXT } else { p.cur };
    p.ret(v);
}
fn get_prio(p: &mut Psp) {
    let v = if p.in_intr.is_some() { err::ILLEGAL_CONTEXT } else { p.thread(p.cur).map(|t| t.prio).unwrap_or(0) };
    p.ret(v);
}
fn exit_status(p: &mut Psp) {
    let id = p.a(0);
    let v = match p.thread(id) {
        None => err::UNKNOWN_THID,
        Some(t) if t.status != DORMANT => err::NOT_DORMANT,
        Some(t) => t.exit_status,
    };
    p.ret(v);
}
fn check_stack(p: &mut Psp) {
    let sp = p.e.cpu.s.r[29];
    let v = p.thread(p.cur).map(|t| sp.wrapping_sub(t.stack)).unwrap_or(0);
    p.ret(v);
}
fn stack_free(p: &mut Psp) {
    let id = if p.a(0) == 0 { p.cur } else { p.a(0) };
    let Some(t) = p.thread(id) else { return p.ret(err::UNKNOWN_THID) };
    // Octets encore à 0xFF depuis le bas de la pile.
    let d = p.mem.slice(t.stack, t.stack_size);
    let n = d.iter().skip(16).position(|&b| b != 0xFF).unwrap_or(d.len() - 16);
    p.ret((n as u32) & !3);
}

fn refer(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let id = if id == 0 { p.cur } else { id };
    let Some(t) = p.thread(id) else { return p.ret(err::UNKNOWN_THID) };
    let new = p.k.sdk_version >= 0x0206_0010;
    let size = p.mem.r32(at);
    if new && size > 108 {
        return p.ret(err::ILLEGAL_SIZE);
    }
    let waiting = t.wait.active;
    let r = Rec::new(if new { 108 } else { 104 })
        .name(&t.name)
        .u(t.attr)
        .u(t.status)
        .u(t.entry)
        .u(t.stack)
        .u(t.stack_size)
        .u(t.gp)
        .u(t.init_prio)
        .u(t.prio)
        .u(if waiting { t.wait.kind.code() } else { 0 })
        .u(if waiting { t.wait.id } else { 0 })
        .u(t.wakeups)
        .u(t.exit_status)
        .d(0)
        .u(t.intr_preempt)
        .u(t.thread_preempt)
        .u(t.releases);
    let r = if new { r.u(0) } else { r };
    put_struct(p, at, &r.0);
    p.ret(0);
}
fn refer_run(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let id = if id == 0 { p.cur } else { id };
    let Some(t) = p.thread(id) else { return p.ret(err::UNKNOWN_THID) };
    let w = t.wait.active;
    let r = Rec::new(44).u(t.status).u(t.prio).u(if w { t.wait.kind.code() } else { 0 }).u(if w { t.wait.id } else { 0 }).u(t.wakeups).d(0).u(t.intr_preempt).u(t.thread_preempt).u(t.releases);
    put_struct(p, at, &r.0);
    p.ret(0);
}
fn refer_system(p: &mut Psp) {
    let at = p.a(0);
    let r = Rec::new(28).u(0).d(0).u(0).u(0).u(0);
    put_struct(p, at, &r.0);
    p.ret(0);
}

fn suspend_dispatch(p: &mut Psp) {
    if !p.intr_enabled {
        return p.ret(0x8002_0066);
    }
    let v = p.dispatch as u32;
    p.dispatch = false;
    p.ret(v);
}
fn resume_dispatch(p: &mut Psp) {
    if !p.intr_enabled {
        return p.ret(0x8002_0066);
    }
    p.dispatch = p.a(0) != 0;
    p.resched = true;
    p.ret(0);
}

fn extend_stack(p: &mut Psp) {
    let (size, func, arg) = (p.a(0), p.a(1), p.a(2));
    if size < 0x200 {
        return p.ret(err::ILLEGAL_STACK);
    }
    let size = (size + 0xFF) & !0xFF;
    let Some(st) = p.k.user.alloc(size, 256, Where::Low, "stack/extended") else { return p.ret(err::NO_MEMORY) };
    let mut regs = p.e.cpu.s.clone();
    regs.r[2] = 0;
    let th = p.cur;
    p.mem.slice(st, size).fill(0xFF);
    let old = p.thread(th).map(|t| t.k0).unwrap_or(0);
    let top = st + size;
    let k0: Vec<u8> = p.mem.slice(old, 256).to_vec();
    p.mem.write(top - 256, &k0);
    p.mem.w32(top - 256 + 0xC8, st);
    let t = p.thread_mut(th).unwrap();
    t.ext.push((regs, st, size));
    let s = &mut p.e.cpu.s;
    s.r[29] = top - 256 - 64;
    s.r[4] = arg;
    s.r[26] = top - 256;
    s.r[31] = RET_THREAD;
    s.pc = func;
}

fn idlist(p: &mut Psp) {
    let (kind, at, n, out) = (p.a(0), p.a(1), p.a(2), p.a(3));
    let m = |o: &Obj, id: u32, k: u32, p: &Psp| -> bool {
        match (k, o) {
            (1, Obj::Thread(_)) | (2, Obj::Sema(_)) | (3, Obj::Evf(_)) | (4, Obj::Mbx(_)) | (5, Obj::Vpl(_)) | (6, Obj::Fpl(_)) | (7, Obj::Pipe(_)) => true,
            (8, Obj::Callback(_)) | (9, Obj::EventHandler(_)) | (10, Obj::Alarm(_)) | (11, Obj::VTimer(_)) | (12, Obj::Mutex(_)) | (13, Obj::LwMutex(_)) | (14, Obj::Tls(_)) => true,
            (64, Obj::Thread(t)) => t.status & WAIT != 0 && t.wait.kind == W::Sleep,
            (65, Obj::Thread(t)) => t.status & WAIT != 0 && t.wait.kind == W::Delay,
            (66, Obj::Thread(t)) => t.status & SUSPEND != 0,
            (67, Obj::Thread(t)) => t.status == DORMANT,
            _ => {
                let _ = (id, p);
                false
            }
        }
    };
    if !(1..=14).contains(&kind) && !(64..=67).contains(&kind) {
        return p.ret(0x8002_01BB);
    }
    if at == 0 && n > 0 || n > 0x2_0000 {
        return p.ret(err::ILLEGAL_ADDR);
    }
    let mut l: Vec<u32> = p.objs.iter().filter(|(&id, o)| m(o, id, kind, p)).map(|(&id, _)| id).collect();
    l.sort();
    if out != 0 {
        p.mem.w32(out, l.len() as u32);
    }
    let k = l.len().min(n as usize);
    for (i, id) in l.iter().take(k).enumerate() {
        p.mem.w32(at + 4 * i as u32, *id);
    }
    p.ret(k as u32);
}
fn idtype(p: &mut Psp) {
    let id = p.a(0);
    let v = match p.objs.get(&id) {
        Some(Obj::Thread(_)) => 1,
        Some(Obj::Sema(_)) => 2,
        Some(Obj::Evf(_)) => 3,
        Some(Obj::Mbx(_)) => 4,
        Some(Obj::Vpl(_)) => 5,
        Some(Obj::Fpl(_)) => 6,
        Some(Obj::Pipe(_)) => 7,
        Some(Obj::Callback(_)) => 8,
        Some(Obj::EventHandler(_)) => 9,
        Some(Obj::Alarm(_)) => 10,
        Some(Obj::VTimer(_)) => 11,
        Some(Obj::Mutex(_)) => 12,
        Some(Obj::LwMutex(_)) => 13,
        Some(Obj::Tls(_)) => 14,
        _ => 0x8002_00D2,
    };
    p.ret(v);
}

fn time_wide(p: &mut Psp) {
    let v = p.now_us();
    p.ret64(v);
}
fn check_callback(p: &mut Psp) {
    let th = p.cur;
    if p.in_intr.is_some() {
        return p.ret(err::ILLEGAL_CONTEXT);
    }
    p.ret(0);
    if p.thread(th).is_some_and(|t| t.frames.iter().any(|f| f.post.is_none())) {
        return p.ret(err::ILLEGAL_CONTEXT);
    }
    if p.has_callback(th) {
        p.run_callback(th, true);
    }
}
fn change_attr(p: &mut Psp) {
    let (unk, set) = (p.a(0), p.a(1));
    let th = p.cur;
    if unk & !0x4000 != 0 || set & !0x4000 != 0 {
        return p.ret(err::ILLEGAL_ATTR);
    }
    if let Some(t) = p.thread_mut(th) {
        t.attr = t.attr & !unk | set;
    }
    p.ret(0);
}
fn ok(p: &mut Psp) {
    p.ret(0);
}

pub const TABLE: &[(&str, F)] = &[
    ("sceKernelCreateThread", create),
    ("sceKernelStartThread", start),
    ("sceKernelExitThread", exit),
    ("_sceKernelExitThread", exit_raw),
    ("sceKernelExitDeleteThread", exit_delete),
    ("sceKernelDeleteThread", delete),
    ("sceKernelTerminateThread", terminate),
    ("sceKernelTerminateDeleteThread", terminate_delete),
    ("sceKernelWaitThreadEnd", |p| wait_end(p, false)),
    ("sceKernelWaitThreadEndCB", |p| wait_end(p, true)),
    ("sceKernelSleepThread", |p| sleep(p, false)),
    ("sceKernelSleepThreadCB", |p| sleep(p, true)),
    ("sceKernelWakeupThread", wakeup),
    ("sceKernelCancelWakeupThread", cancel_wakeup),
    ("sceKernelDelayThread", |p| delay(p, p.a(0) as u64, false)),
    ("sceKernelDelayThreadCB", |p| delay(p, p.a(0) as u64, true)),
    ("sceKernelDelaySysClockThread", |p| delay(p, p.mem.r64(p.a(0)), false)),
    ("sceKernelDelaySysClockThreadCB", |p| delay(p, p.mem.r64(p.a(0)), true)),
    ("sceKernelSuspendThread", suspend),
    ("sceKernelResumeThread", resume),
    ("sceKernelReleaseWaitThread", release_wait),
    ("sceKernelChangeThreadPriority", change_prio),
    ("sceKernelRotateThreadReadyQueue", rotate),
    ("sceKernelGetThreadId", get_id),
    ("sceKernelGetThreadCurrentPriority", get_prio),
    ("sceKernelGetThreadExitStatus", exit_status),
    ("sceKernelCheckThreadStack", check_stack),
    ("sceKernelGetThreadStackFreeSize", stack_free),
    ("sceKernelReferThreadStatus", refer),
    ("sceKernelReferThreadRunStatus", refer_run),
    ("sceKernelReferSystemStatus", refer_system),
    ("sceKernelSuspendDispatchThread", suspend_dispatch),
    ("sceKernelResumeDispatchThread", resume_dispatch),
    ("sceKernelExtendThreadStack", extend_stack),
    ("sceKernelGetThreadmanIdList", idlist),
    ("sceKernelGetThreadmanIdType", idtype),
    ("sceKernelCheckCallback", check_callback),
    ("sceKernelChangeCurrentThreadAttr", change_attr),
    ("sceKernelReferThreadProfiler", ok),
    ("sceKernelReferGlobalProfiler", ok),
    ("sceKernelGetSystemTimeWide", time_wide),
    ("sceKernelGetSystemTimeLow", |p| {
        let v = p.now_us() as u32;
        p.ret(v)
    }),
    ("sceKernelGetSystemTime", |p| {
        let (a, v) = (p.a(0), p.now_us());
        if p.mem.valid(a) {
            p.mem.w64(a, v);
        }
        p.ret(0)
    }),
    ("sceKernelUSec2SysClock", |p| {
        let (us, a) = (p.a(0), p.a(1));
        p.mem.w64(a, us as u64);
        p.ret(0)
    }),
    ("sceKernelUSec2SysClockWide", |p| {
        let us = p.a(0);
        p.ret64(us as u64)
    }),
    ("sceKernelSysClock2USec", |p| {
        let (c, s, u) = (p.mem.r64(p.a(0)), p.a(1), p.a(2));
        if s != 0 {
            p.mem.w32(s, (c / 1_000_000) as u32);
            p.mem.w32(u, (c % 1_000_000) as u32);
        } else {
            p.mem.w32(u, c as u32);
        }
        p.ret(0)
    }),
    ("sceKernelSysClock2USecWide", |p| {
        let (c, s, u) = (p.a64(0), p.a(2), p.a(3));
        if s != 0 {
            p.mem.w32(s, (c / 1_000_000) as u32);
            p.mem.w32(u, (c % 1_000_000) as u32);
        } else {
            p.mem.w32(u, c as u32);
        }
        p.ret(0)
    }),
    ("sceKernelReferThreadEventHandlerStatus", ok),
    ("sceKernelDonateWakeupThread", ok),
];

#[allow(dead_code)]
fn unused(p: &Psp) {
    let _ = p.target(0);
}
