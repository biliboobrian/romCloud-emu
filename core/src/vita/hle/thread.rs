//! Fils, attentes, rappels, modules, processus.
use super::{err, Obj, F};
use crate::arm7::Regs;
use crate::vita::{Ev, Vita, MHZ, RET_CALL, RET_EXIT};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Dormant,
    Ready,
    Waiting,
}

/// Ce qu'attend un fil.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Wait {
    None,
    Delay,
    End(u32, u32),
    Sema(u32, i32),
    Evf(u32, u32, u32, u32),
    Mutex(u32, i32),
    Cond(u32),
    RwRead(u32),
    RwWrite(u32),
    /// Tube, adresse, taille, mode, adresse du compte rendu.
    Send(u32, u32, u32, u32, u32),
    Recv(u32, u32, u32, u32, u32),
    Vblank(u64),
    Flip(u64),
    Audio(u32),
    Signal,
    Timer(u32, u32),
    Gxm,
    Queue,
}

/// Suite d'un appel de fonction du programme par le noyau.
#[derive(Clone, Copy, Debug)]
pub enum After {
    /// L'appel système en cours est refait.
    Again,
    Return(u32),
    /// module_start : module, adresse du résultat, valeur rendue par l'appel.
    Start(u32, u32, u32),
}

pub struct Frame {
    pub regs: Box<Regs>,
    pub after: After,
    pub cb: u32,
}

pub struct Thread {
    pub name: String,
    pub entry: u32,
    pub init_prio: i32,
    pub prio: i32,
    pub affinity: u32,
    pub init_affinity: u32,
    pub stack: u32,
    pub stack_size: u32,
    pub tls: u32,
    pub attr: u32,
    pub state: State,
    pub wait: Wait,
    /// Attente interrompue par les rappels.
    pub cb_wait: bool,
    pub wait_seq: u64,
    pub timeout_ptr: u32,
    pub deadline: u64,
    pub regs: Regs,
    /// Registres changés par le noyau pendant l'exécution du fil.
    pub regs_set: bool,
    pub seq: u64,
    pub exit: u32,
    pub signal: bool,
    pub frames: Vec<Frame>,
    pub callbacks: Vec<u32>,
    pub run: u64,
    pub delete_on_exit: bool,
    /// Valeur rendue quand le mutex attendu (après une condition) sera pris.
    pub pending: u32,
}

/// Priorité : absolue (64 à 191) ou relative à celle du processus (0x10000100).
fn priority(p: u32) -> i32 {
    let p = p as i32;
    if p & 0x1000_0000 != 0 { 160 + (p & 0xFFFF) - 0x100 } else { p }
}

impl Vita {
    pub fn create_thread(&mut self, name: &str, entry: u32, prio: u32, stack_size: u32, affinity: u32) -> u32 {
        let stack_size = (stack_size.max(0x1000) + 0xFFF) & !0xFFF;
        let Some(stack) = self.main.alloc_high(stack_size) else { return err::NO_FREE_PHYSICAL };
        self.mem.slice_mut(stack, stack_size).fill(0xCC);
        // Zone propre au fil : 0x800 octets du noyau, puis celle du module (après 8 octets d'en-tête).
        let (src, filesz, memsz) = self.k.tls;
        let Some(tls) = self.main.alloc_high(0x800 + 16 + memsz) else { return err::NO_FREE_PHYSICAL };
        self.mem.slice_mut(tls, 0x800 + 16 + memsz).fill(0);
        if filesz != 0 {
            let d = self.mem.slice(src, filesz).to_vec();
            self.mem.slice_mut(tls + 0x808, filesz).copy_from_slice(&d);
        }
        let prio = priority(prio);
        // Masque : bits 16 à 18 ; 0 : tous les cœurs.
        let aff = match affinity >> 16 & 7 {
            0 => 7,
            a => a,
        };
        let t = Thread {
            name: name.into(),
            entry,
            init_prio: prio,
            prio,
            affinity: aff,
            init_affinity: aff,
            stack,
            stack_size,
            tls,
            attr: 0,
            state: State::Dormant,
            wait: Wait::None,
            cb_wait: false,
            wait_seq: 0,
            timeout_ptr: 0,
            deadline: 0,
            regs: Regs::new(),
            regs_set: false,
            seq: 0,
            exit: 0,
            signal: false,
            frames: Vec::new(),
            callbacks: Vec::new(),
            run: 0,
            delete_on_exit: false,
            pending: 0,
        };
        self.add(Obj::Thread(Box::new(t)))
    }

    /// Démarre un fil ; `arg` est copié en haut de sa pile.
    pub fn start_thread(&mut self, id: u32, arg: &[u8]) -> u32 {
        let seq = self.ready_seq;
        self.ready_seq += 1;
        let mem = self.mem;
        let Some(t) = self.thread_mut(id) else { return err::UNKNOWN_THREAD };
        if t.state != State::Dormant {
            return err::NOT_DORMANT;
        }
        let n = arg.len() as u32;
        let sp = (t.stack + t.stack_size - n) & !15;
        mem.slice_mut(sp, n).copy_from_slice(arg);
        let mut r = Regs::new();
        r.r[0] = n;
        r.r[1] = if n != 0 { sp } else { 0 };
        r.r[13] = sp;
        r.r[14] = RET_EXIT;
        r.r[15] = t.entry;
        r.tls_ro = t.tls + 0x800;
        t.regs = r;
        t.prio = t.init_prio;
        t.state = State::Ready;
        t.wait = Wait::None;
        t.frames.clear();
        t.seq = seq;
        self.resched = true;
        0
    }

    /// Fin d'un fil.
    pub fn exit_thread(&mut self, id: u32, status: u32, delete: bool) {
        let Some(t) = self.thread_mut(id) else { return };
        t.state = State::Dormant;
        t.wait = Wait::None;
        t.exit = status;
        t.frames.clear();
        let del = delete || t.delete_on_exit;
        self.blocked = true;
        for w in self.waiters(|w| matches!(w, Wait::End(i, _) if i == id)) {
            if let Some(Wait::End(_, p)) = self.thread(w).map(|t| t.wait) {
                if p != 0 {
                    self.mem.w32(p, status);
                }
            }
            self.wake(w, 0);
        }
        if del {
            self.delete_thread(id);
        }
        // Plus aucun fil : fin du programme.
        if !self.objs.values().any(|o| matches!(o, Obj::Thread(t) if t.state != State::Dormant && t.wait != Wait::Queue)) {
            self.stop = true;
        }
    }
    fn delete_thread(&mut self, id: u32) {
        if let Some(t) = self.thread(id) {
            let (s, l) = (t.stack, t.tls);
            self.main.free(s);
            self.main.free(l);
            self.objs.remove(&id);
        }
    }

    // --- Attentes ---

    /// Met le fil courant en attente ; `timeout` : adresse d'un délai en microsecondes, ou 0.
    pub fn wait(&mut self, w: Wait, timeout: u32, cb: bool) -> u32 {
        let id = self.cur;
        let us = if timeout != 0 { Some(self.mem.r32(timeout) as u64) } else { None };
        self.wait_us(id, w, us, timeout, cb)
    }
    pub fn wait_us(&mut self, id: u32, w: Wait, us: Option<u64>, ptr: u32, cb: bool) -> u32 {
        self.seq_next();
        let (seq, now) = (self.ready_seq, self.now());
        let Some(t) = self.thread_mut(id) else { return 0 };
        t.state = State::Waiting;
        t.wait = w;
        t.cb_wait = cb;
        t.wait_seq = seq;
        t.timeout_ptr = ptr;
        t.deadline = us.map_or(0, |u| now + u * MHZ);
        self.blocked = true;
        if let Some(u) = us {
            self.schedule(u.max(1) * MHZ, Ev::Wake(id, seq));
        }
        0
    }
    fn seq_next(&mut self) {
        self.ready_seq += 1;
    }
    /// Réveille un fil avec la valeur rendue par son appel.
    pub fn wake(&mut self, id: u32, ret: u32) {
        self.seq_next();
        let (seq, now, mem, cur) = (self.ready_seq, self.now(), self.mem, self.cur);
        let Some(t) = self.thread_mut(id) else { return };
        if t.state != State::Waiting {
            return;
        }
        if t.timeout_ptr != 0 {
            mem.w32(t.timeout_ptr, (t.deadline.saturating_sub(now) / MHZ) as u32);
        }
        t.state = State::Ready;
        t.wait = Wait::None;
        t.wait_seq = 0;
        t.timeout_ptr = 0;
        t.cb_wait = false;
        t.seq = seq;
        t.regs.r[0] = ret;
        if id == cur {
            self.e.cpu.s.r[0] = ret;
        } else {
            self.resched = true;
        }
    }
    pub fn timeout(&mut self, id: u32, seq: u64) {
        let Some(t) = self.thread(id) else { return };
        if t.state != State::Waiting || t.wait_seq != seq {
            return;
        }
        let (w, p) = (t.wait, t.timeout_ptr);
        if p != 0 {
            self.mem.w32(p, 0);
        }
        if let Some(t) = self.thread_mut(id) {
            t.timeout_ptr = 0;
        }
        match w {
            Wait::Delay => self.wake(id, 0),
            Wait::Cond(c) => self.cond_timeout(id, c),
            _ => self.wake(id, err::WAIT_TIMEOUT),
        }
    }
    /// Fils en attente, dans l'ordre de priorité puis d'arrivée.
    pub fn waiters(&self, f: impl Fn(Wait) -> bool) -> Vec<u32> {
        let mut v: Vec<(i32, u64, u32)> = self.objs.iter().filter_map(|(&id, o)| if let Obj::Thread(t) = o { (t.state == State::Waiting && f(t.wait)).then_some((t.prio, t.wait_seq, id)) } else { None }).collect();
        v.sort_unstable();
        v.into_iter().map(|x| x.2).collect()
    }
    /// Comme `waiters`, dans l'ordre d'arrivée seul si l'objet le demande.
    pub fn waiters_attr(&self, attr: u32, f: impl Fn(Wait) -> bool) -> Vec<u32> {
        let mut v = self.waiters(f);
        if attr & 0x2000 == 0 {
            v.sort_by_key(|&id| self.thread(id).map_or(0, |t| t.wait_seq));
        }
        v
    }

    // --- Fonctions du programme appelées par le noyau ---

    /// Le fil courant exécute `f`, puis `after`.
    pub fn call(&mut self, f: u32, args: &[u32], after: After, cb: u32) {
        let mut regs = self.e.cpu.s.clone();
        if let After::Again = after {
            regs.r[15] = regs.r[15].wrapping_sub(4);
        }
        let id = self.cur;
        if let Some(t) = self.thread_mut(id) {
            t.frames.push(Frame { regs: Box::new(regs), after, cb });
        }
        let s = &mut self.e.cpu.s;
        for (i, &a) in args.iter().enumerate() {
            s.r[i] = a;
        }
        s.r[13] = (s.r[13] - 64) & !7;
        s.r[14] = RET_CALL;
        s.r[15] = f;
        s.it = 0;
        self.blocked = true;
    }
    pub fn end_call(&mut self) {
        let r = self.e.cpu.s.r[0];
        let id = self.cur;
        let Some(f) = self.thread_mut(id).and_then(|t| t.frames.pop()) else {
            return self.exit_thread(id, r, false);
        };
        self.e.cpu.s = *f.regs;
        match f.after {
            After::Again => {}
            After::Return(v) => self.e.cpu.s.r[0] = v,
            After::Start(m, p, v) => {
                if p != 0 {
                    self.mem.w32(p, r);
                }
                if let Some(m) = self.modules.iter_mut().find(|x| x.id == m) {
                    m.started = true;
                }
                self.e.cpu.s.r[0] = v;
            }
        }
        // Un rappel qui rend une valeur non nulle est supprimé.
        if f.cb != 0 && r != 0 {
            self.delete_callback(f.cb);
        }
    }
    /// Rappel en attente pour le fil courant : lancé, et l'appel en cours sera refait.
    pub fn run_callback(&mut self) -> bool {
        let id = self.cur;
        let Some(t) = self.thread(id) else { return false };
        let l = t.callbacks.clone();
        for c in l {
            if let Some(Obj::Callback(x)) = self.objs.get_mut(&c) {
                if x.count > 0 {
                    let (f, args) = (x.func, [x.notifier, x.count, x.arg, x.common]);
                    x.count = 0;
                    x.arg = 0;
                    self.call(f, &args, After::Again, c);
                    return true;
                }
            }
        }
        false
    }
    /// Un rappel vient d'être signalé : réveille son fil s'il attend avec rappels.
    pub fn callback_ready(&mut self, id: u32) {
        let Some(t) = self.thread_mut(id) else { return };
        if t.state == State::Waiting && t.cb_wait {
            // L'appel sera refait : il trouvera le rappel.
            t.state = State::Ready;
            t.wait = Wait::None;
            t.wait_seq = 0;
            t.regs.r[15] = t.regs.r[15].wrapping_sub(4);
            self.resched = true;
        }
    }
    fn cur_mut(&mut self) -> &mut Thread {
        let id = self.cur;
        self.thread_mut(id).unwrap()
    }
    /// 0 : le fil courant.
    fn tid(&self, i: usize) -> u32 {
        match self.a(i) {
            0 => self.cur,
            x => x,
        }
    }
}

// --- Fils ---

fn create(v: &mut Vita) -> u32 {
    let (name, entry, prio, stack) = (v.mem.cstr(v.a(0)), v.a(1), v.a(2), v.a(3));
    let aff = v.a(5);
    let p = priority(prio);
    if !(64..=191).contains(&p) {
        return err::ILLEGAL_PRIORITY;
    }
    v.create_thread(&name, entry, prio, stack, aff)
}
fn start(v: &mut Vita) -> u32 {
    let (id, n, p) = (v.a(0), v.a(1), v.a(2));
    let d = if p != 0 { v.mem.slice(p, n).to_vec() } else { Vec::new() };
    v.start_thread(id, &d)
}
fn exit(v: &mut Vita) -> u32 {
    let (id, s) = (v.cur, v.a(0));
    v.exit_thread(id, s, false);
    0
}
fn exit_delete(v: &mut Vita) -> u32 {
    let (id, s) = (v.cur, v.a(0));
    v.exit_thread(id, s, true);
    0
}
fn delete(v: &mut Vita) -> u32 {
    let id = v.a(0);
    match v.thread(id) {
        None => err::UNKNOWN_THREAD,
        Some(t) if t.state != State::Dormant => err::NOT_DORMANT,
        _ => {
            v.delete_thread(id);
            0
        }
    }
}
fn wait_end_cb(v: &mut Vita, cb: bool) -> u32 {
    if cb && v.run_callback() {
        return 0;
    }
    let (id, st, to) = (v.a(0), v.a(1), v.a(2));
    let Some(t) = v.thread(id) else { return err::UNKNOWN_THREAD };
    if t.state == State::Dormant {
        let e = t.exit;
        if st != 0 {
            v.mem.w32(st, e);
        }
        return 0;
    }
    v.wait(Wait::End(id, st), to, cb)
}
fn wait_end(v: &mut Vita) -> u32 {
    wait_end_cb(v, false)
}
fn wait_endcb(v: &mut Vita) -> u32 {
    wait_end_cb(v, true)
}
fn delay(v: &mut Vita) -> u32 {
    let (id, us) = (v.cur, v.a(0) as u64);
    v.wait_us(id, Wait::Delay, Some(us.max(1)), 0, false)
}
fn delay_cb(v: &mut Vita) -> u32 {
    if v.run_callback() {
        return 0;
    }
    let (id, us) = (v.cur, v.a(0) as u64);
    v.wait_us(id, Wait::Delay, Some(us.max(1)), 0, true)
}
fn thread_id(v: &mut Vita) -> u32 {
    v.cur
}
fn cur_prio(v: &mut Vita) -> u32 {
    v.cur_mut().prio as u32
}
fn change_prio(v: &mut Vita) -> u32 {
    let (id, p) = (v.tid(0), v.a(1));
    let Some(t) = v.thread_mut(id) else { return err::UNKNOWN_THREAD };
    t.prio = if p == 0 { t.init_prio } else { priority(p) };
    v.resched = true;
    0
}
fn get_aff(v: &mut Vita) -> u32 {
    let id = v.tid(0);
    v.thread(id).map_or(err::UNKNOWN_THREAD, |t| t.affinity << 16)
}
fn set_aff(v: &mut Vita) -> u32 {
    let (id, m) = (v.tid(0), v.a(1));
    let Some(t) = v.thread_mut(id) else { return err::UNKNOWN_THREAD };
    let old = t.affinity << 16;
    t.affinity = match m >> 16 & 7 {
        0 => 7,
        a => a,
    };
    old
}
fn exit_status(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    let Some(t) = v.thread(id) else { return err::UNKNOWN_THREAD };
    if t.state != State::Dormant {
        return 0x8002_8029;
    }
    v.mem.w32(p, t.exit);
    0
}
fn zero(_: &mut Vita) -> u32 {
    0
}
fn stack_free(v: &mut Vita) -> u32 {
    let id = v.tid(0);
    let Some(t) = v.thread(id) else { return err::UNKNOWN_THREAD };
    let s = v.mem.slice(t.stack, t.stack_size);
    s.iter().take_while(|&&b| b == 0xCC).count() as u32
}
fn check_stack(v: &mut Vita) -> u32 {
    let sp = v.e.cpu.s.r[13];
    let t = v.cur_mut();
    sp.saturating_sub(t.stack)
}
fn info(v: &mut Vita) -> u32 {
    let (id, p) = (v.tid(0), v.a(1));
    let Some(t) = v.thread(id) else { return err::UNKNOWN_THREAD };
    let m = v.mem;
    m.slice_mut(p + 4, 0x7C).fill(0);
    let n = t.name.as_bytes();
    let n = &n[..n.len().min(31)];
    m.slice_mut(p + 8, n.len() as u32).copy_from_slice(n);
    let status = match t.state {
        State::Dormant => 16,
        State::Waiting => 8,
        State::Ready if id == v.cur => 1,
        State::Ready => 2,
    };
    let wait_type = match t.wait {
        Wait::None => 0,
        Wait::Delay => 1,
        _ => 2,
    };
    for (o, w) in [(0x28, t.attr), (0x2C, status), (0x30, t.entry), (0x34, t.stack), (0x38, t.stack_size), (0x3C, t.init_prio as u32), (0x40, t.prio as u32), (0x44, t.init_affinity << 16), (0x48, t.affinity << 16), (0x54, wait_type), (0x5C, t.exit)] {
        m.w32(p + o, w);
    }
    m.w64(p + 0x60, t.run / MHZ);
    0
}
fn tls_addr(v: &mut Vita) -> u32 {
    let k = v.a(0);
    let t = v.cur_mut();
    if k < 0x100 { t.tls + 4 * k } else { 0 }
}
fn thread_tls(v: &mut Vita) -> u32 {
    let (id, k) = (v.tid(0), v.a(1));
    v.thread(id).filter(|_| k < 0x100).map_or(0, |t| t.tls + 4 * k)
}
fn change_attr(v: &mut Vita) -> u32 {
    let (c, s) = (v.a(0), v.a(1));
    let t = v.cur_mut();
    t.attr = t.attr & !c | s;
    0
}
fn system_time(v: &mut Vita) -> u32 {
    let t = v.now_us();
    v.ret64(t)
}
fn time_low(v: &mut Vita) -> u32 {
    v.now_us() as u32
}
fn time_ptr(v: &mut Vita) -> u32 {
    let (p, t) = (v.a(0), v.now_us());
    v.mem.w64(p, t);
    0
}
fn process_id(_: &mut Vita) -> u32 {
    0x1_0005
}
fn uid_class(v: &mut Vita) -> u32 {
    match v.objs.get(&v.a(0)) {
        Some(Obj::Thread(_)) => 1,
        Some(Obj::Sema(_)) => 2,
        Some(Obj::Evf(_)) => 3,
        Some(Obj::Pipe(_)) => 7,
        Some(Obj::Callback(_)) => 8,
        _ => err::INVALID_UID,
    }
}

// --- Modules et processus ---

fn module_by_path(v: &mut Vita, path: &str) -> Result<u32, u32> {
    let Some(d) = v.fs.slurp(path) else { return Err(err::MODULE_NOT_FOUND) };
    v.load_module(&d, path).map_err(|m| {
        v.warn(&format!("module {path} : {m}"));
        err::MODULE_ERROR
    })
}
fn load(v: &mut Vita) -> u32 {
    let p = v.mem.cstr(v.a(0));
    module_by_path(v, &p).unwrap_or_else(|e| e)
}
fn run_start(v: &mut Vita, id: u32, n: u32, p: u32, res: u32, ret: u32) -> u32 {
    let Some(m) = v.modules.iter_mut().find(|m| m.id == id) else { return err::INVALID_UID };
    let f = m.info.start;
    if f == 0 {
        m.started = true;
        if res != 0 {
            v.mem.w32(res, 0);
        }
        return ret;
    }
    v.call(f, &[n, p], After::Start(id, res, ret), 0);
    0
}
fn load_start(v: &mut Vita) -> u32 {
    let path = v.mem.cstr(v.a(0));
    let (n, p, res) = (v.a(1), v.a(2), v.a(5));
    match module_by_path(v, &path) {
        Ok(id) => run_start(v, id, n, p, res, id),
        Err(e) => e,
    }
}
fn start_module(v: &mut Vita) -> u32 {
    let (id, n, p, res) = (v.a(0), v.a(1), v.a(2), v.a(5));
    run_start(v, id, n, p, res, 0)
}
fn stop_module(v: &mut Vita) -> u32 {
    let (id, n, p, res) = (v.a(0), v.a(1), v.a(2), v.a(5));
    let Some(m) = v.modules.iter_mut().find(|m| m.id == id) else { return err::INVALID_UID };
    m.started = false;
    let f = m.info.stop;
    if f != 0 {
        v.call(f, &[n, p], After::Start(0, res, 0), 0);
    } else if res != 0 {
        v.mem.w32(res, 0);
    }
    0
}
fn drop_module(v: &mut Vita, id: u32) -> u32 {
    let Some(k) = v.modules.iter().position(|m| m.id == id) else { return err::INVALID_UID };
    let m = v.modules.remove(k);
    for b in m.blocks {
        v.main.free(b);
    }
    v.e.invalidate();
    0
}
fn unload(v: &mut Vita) -> u32 {
    let id = v.a(0);
    drop_module(v, id)
}
fn stop_unload(v: &mut Vita) -> u32 {
    // Arrêt sans module_stop : le code du module est rendu aussitôt.
    let (id, res) = (v.a(0), v.a(5));
    if res != 0 {
        v.mem.w32(res, 0);
    }
    drop_module(v, id)
}
fn module_info(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    let Some(m) = v.modules.iter().find(|m| m.id == id) else { return err::INVALID_UID };
    let mem = v.mem;
    mem.slice_mut(p + 4, 0x1B4).fill(0);
    mem.w32(p + 4, id);
    mem.w16(p + 8, m.info.attr as u16);
    mem.w16(p + 10, 0x0101);
    let put = |o: u32, s: &str, n: usize| {
        let b = s.as_bytes();
        let b = &b[..b.len().min(n - 1)];
        mem.slice_mut(p + o, b.len() as u32).copy_from_slice(b);
    };
    put(0xC, &m.info.name, 28);
    for (o, w) in [(0x2C, m.info.start), (0x30, m.info.stop), (0x38, m.info.exidx.0), (0x3C, m.info.exidx.1), (0x40, m.info.extab.0), (0x44, m.info.extab.1), (0x48, m.info.tls.0), (0x4C, m.info.tls.1), (0x50, m.info.tls.2)] {
        mem.w32(p + o, w);
    }
    put(0x54, &m.path, 256);
    for (i, &(a, n, fl)) in m.segs.iter().take(4).enumerate() {
        let s = p + 0x154 + 24 * i as u32;
        for (k, w) in [24, fl, a, n, n].into_iter().enumerate() {
            mem.w32(s + 4 * k as u32, w);
        }
    }
    mem.w32(p + 0x1B4, if m.started { 6 } else { 2 });
    0
}
fn module_list(v: &mut Vita) -> u32 {
    let (ids, n) = (v.a(1), v.a(2));
    let max = v.mem.r32(n) as usize;
    let l: Vec<u32> = v.modules.iter().map(|m| m.id).take(max).collect();
    for (i, id) in l.iter().enumerate() {
        v.mem.w32(ids + 4 * i as u32, *id);
    }
    v.mem.w32(n, l.len() as u32);
    0
}
fn module_by_addr(v: &mut Vita) -> u32 {
    let a = v.a(0);
    v.modules.iter().find(|m| m.segs.iter().any(|s| a >= s.0 && a - s.0 < s.1)).map_or(err::INVALID_UID, |m| m.id)
}
fn exit_process(v: &mut Vita) -> u32 {
    let c = v.a(0);
    if c != 0 {
        v.warn(&format!("fin du programme, code {c:x}"));
    }
    v.stop = true;
    v.blocked = true;
    0
}
fn abort(v: &mut Vita) -> u32 {
    let lr = v.e.cpu.s.r[14];
    v.warn(&format!("abandon demandé par le programme (lr {lr:08x})"));
    v.stop = true;
    v.blocked = true;
    0
}
fn process_param(v: &mut Vita) -> u32 {
    v.k.process_param
}
fn sw_version(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.slice_mut(p + 4, 28).fill(0);
    v.mem.slice_mut(p + 4, 4).copy_from_slice(b"3.60");
    v.mem.w32(p + 32, 0x0360_0000);
    0
}
fn stdout(_: &mut Vita) -> u32 {
    1
}
fn stderr(_: &mut Vita) -> u32 {
    2
}
fn libc_time(v: &mut Vita) -> u32 {
    let t = ((v.k.rtc + v.now_us()) / 1_000_000) as u32;
    let p = v.a(0);
    if p != 0 {
        v.mem.w32(p, t);
    }
    t
}
fn libc_tod(v: &mut Vita) -> u32 {
    let t = v.k.rtc + v.now_us();
    let (p, z) = (v.a(0), v.a(1));
    if p != 0 {
        v.mem.w32(p, (t / 1_000_000) as u32);
        v.mem.w32(p + 4, (t % 1_000_000) as u32);
    }
    if z != 0 {
        v.mem.w64(z, 0);
    }
    0
}
fn random(v: &mut Vita) -> u32 {
    let (p, n) = (v.a(0), v.a(1));
    for b in v.mem.slice_mut(p, n) {
        v.k.random ^= v.k.random << 13;
        v.k.random ^= v.k.random >> 7;
        v.k.random ^= v.k.random << 17;
        *b = (v.k.random >> 32) as u8;
    }
    0
}
fn cpu_id(_: &mut Vita) -> u32 {
    0
}
fn atomic(v: &mut Vita, f: fn(u32, u32) -> u32) -> u32 {
    let (p, x) = (v.a(0), v.a(1));
    let o = v.mem.r32(p);
    v.mem.w32(p, f(o, x));
    o
}
fn at_add(v: &mut Vita) -> u32 {
    atomic(v, |a, b| a.wrapping_add(b))
}
fn at_sub(v: &mut Vita) -> u32 {
    atomic(v, |a, b| a.wrapping_sub(b))
}
fn at_or(v: &mut Vita) -> u32 {
    atomic(v, |a, b| a | b)
}
fn at_and(v: &mut Vita) -> u32 {
    atomic(v, |a, b| a & b)
}
fn at_set(v: &mut Vita) -> u32 {
    atomic(v, |_, b| b)
}
fn at_cas(v: &mut Vita) -> u32 {
    let (p, c, x) = (v.a(0), v.a(1), v.a(2));
    let o = v.mem.r32(p);
    if o == c {
        v.mem.w32(p, x);
    }
    o
}
fn idiv0(v: &mut Vita) -> u32 {
    v.warn("division par zéro");
    0
}

pub const TABLE: &[(&str, F)] = &[
    ("sceKernelCreateThread", create),
    ("sceKernelStartThread", start),
    ("sceKernelExitThread", exit),
    ("sceKernelExitDeleteThread", exit_delete),
    ("sceKernelDeleteThread", delete),
    ("sceKernelWaitThreadEnd", wait_end),
    ("sceKernelWaitThreadEndCB", wait_endcb),
    ("sceKernelDelayThread", delay),
    ("sceKernelDelayThreadCB", delay_cb),
    ("sceKernelDelayThread200", delay),
    ("sceKernelDelayThreadCB200", delay_cb),
    ("sceKernelGetThreadId", thread_id),
    ("sceKernelGetThreadCurrentPriority", cur_prio),
    ("sceKernelChangeThreadPriority", change_prio),
    ("sceKernelChangeThreadPriority2", change_prio),
    ("sceKernelGetThreadCpuAffinityMask", get_aff),
    ("sceKernelGetThreadCpuAffinityMask2", get_aff),
    ("sceKernelChangeThreadCpuAffinityMask", set_aff),
    ("sceKernelGetThreadExitStatus", exit_status),
    ("sceKernelCheckThreadStack", check_stack),
    ("sceKernelGetThreadStackFreeSize", stack_free),
    ("sceKernelGetThreadInfo", info),
    ("sceKernelGetThreadRunStatus", zero),
    ("sceKernelGetSystemInfo", zero),
    ("sceKernelGetTLSAddr", tls_addr),
    ("sceKernelGetThreadTLSAddr", thread_tls),
    ("sceKernelChangeCurrentThreadAttr", change_attr),
    ("sceKernelGetSystemTimeWide", system_time),
    ("sceKernelGetProcessTimeWide", system_time),
    ("sceKernelGetProcessTimeWideCore", system_time),
    ("sceKernelGetProcessTimeLow", time_low),
    ("sceKernelGetProcessTimeLowCore", time_low),
    ("sceKernelLibcClock", time_low),
    ("sceKernelGetProcessTime", time_ptr),
    ("sceKernelGetProcessTimeCore", time_ptr),
    ("sceKernelGetProcessId", process_id),
    ("sceKernelGetCurrentProcess", process_id),
    ("sceKernelGetThreadmgrUIDClass", uid_class),
    ("sceKernelLoadModule", load),
    ("_sceKernelLoadModule", load),
    ("sceKernelLoadStartModule", load_start),
    ("sceKernelStartModule", start_module),
    ("sceKernelStopModule", stop_module),
    ("sceKernelUnloadModule", unload),
    ("sceKernelStopUnloadModule", stop_unload),
    ("sceKernelGetModuleInfo", module_info),
    ("sceKernelGetModuleList", module_list),
    ("sceKernelGetModuleIdByAddr", module_by_addr),
    ("sceKernelExitProcess", exit_process),
    ("_sceKernelExitProcessForUser", exit_process),
    ("sceClibAbort", abort),
    ("sceKernelGetProcessParam", process_param),
    ("sceKernelGetSystemSwVersion", sw_version),
    ("sceKernelGetStdin", zero),
    ("sceKernelGetStdout", stdout),
    ("sceKernelGetStderr", stderr),
    ("sceKernelPowerTick", zero),
    ("sceKernelPowerLock", zero),
    ("sceKernelPowerUnlock", zero),
    ("sceKernelRegisterThreadEventHandler", zero),
    ("sceKernelUnregisterThreadEventHandler", zero),
    ("sceKernelLibcTime", libc_time),
    ("sceKernelLibcGettimeofday", libc_tod),
    ("sceKernelGetRandomNumber", random),
    ("sceKernelCpuId", cpu_id),
    ("sceKernelGetCurrentCpuId", cpu_id),
    ("sceKernelAtomicGetAndAdd32", at_add),
    ("sceKernelAtomicGetAndSub32", at_sub),
    ("sceKernelAtomicGetAndOr32", at_or),
    ("sceKernelAtomicGetAndAnd32", at_and),
    ("sceKernelAtomicGetAndSet32", at_set),
    ("sceKernelAtomicCompareAndSet32", at_cas),
    ("sceKernelRegisterProcessTerminationCallback", zero),
    ("sceKernelUnregisterProcessTerminationCallback", zero),
    ("_sceKernelRegisterLibkernelAddresses", zero),
    ("__sce_aeabi_idiv0", idiv0),
    ("__sce_aeabi_ldiv0", idiv0),
];
