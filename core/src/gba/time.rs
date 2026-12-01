//! Cycles de référence (essais et `--verify`) : l'instruction est refaite par l'interpréteur, puis ses accès
//! au bus sont joués cycle par cycle, tampon de préchargement compris. Le code traduit calcule les mêmes
//! cycles par une formule (voir `arm::recomp`).
use crate::arm::decode::{self, Kind, Op2};
use crate::arm::recomp::Timing;
use crate::arm::{Arm, Bus, LEAD_JUMP};

/// Bus qui retient les accès aux données (adresse, taille) de l'instruction en cours.
pub trait Traced: Bus {
    fn data(&mut self) -> &mut Vec<(u32, u32)>;
}

pub struct Clock {
    pub cycles: u32,
    tm: Timing,
    wait: [[u8; 4]; 256],
    thumb: bool,
    /// Mots prêts, cycles avant le suivant (0 : préchargement arrêté, tampon plein).
    ready: u32,
    left: u32,
    /// Prochain mot lu hors suite (sans préchargement) ; saut à payer.
    nonseq: bool,
    jump: bool,
}

impl Clock {
    pub fn new(tm: Timing, thumb: bool, lead: u32, wait: [[u8; 4]; 256]) -> Clock {
        let mut c = Clock { cycles: 0, tm, wait, thumb, ready: 0, left: 0, nonseq: lead == 1, jump: false };
        if tm.prefetch {
            c.set(lead as i32);
        }
        c
    }
    fn size(&self) -> u32 {
        // Le mot en cours est compté : le tampon est plein avec `size` mots prêts.
        if self.thumb {
            8
        } else {
            4
        }
    }
    fn set(&mut self, lead: i32) {
        let w = self.tm.s as i32;
        if lead < 0 {
            self.ready = 0;
            self.left = -lead as u32;
        } else {
            self.ready = (lead / w + 1) as u32;
            self.left = (w - lead % w) as u32;
            if self.ready == self.size() {
                self.left = 0;
            }
        }
    }
    pub fn lead(&self) -> u32 {
        if self.jump {
            return LEAD_JUMP;
        }
        if !self.tm.prefetch {
            return (self.nonseq && self.tm.rom) as u32;
        }
        let w = self.tm.s as i32;
        (if self.ready == self.size() {
            (self.ready as i32 - 1) * w
        } else if self.ready == 0 {
            -(self.left as i32)
        } else {
            (self.ready as i32 - 1) * w + w - self.left as i32
        }) as u32
    }
    /// Cycles pendant lesquels le préchargement continue.
    fn pass(&mut self, n: u32) {
        self.cycles += n;
        if !self.tm.prefetch {
            return;
        }
        for _ in 0..n {
            if self.ready == self.size() {
                break;
            }
            self.left -= 1;
            if self.left == 0 {
                self.ready += 1;
                self.left = if self.ready == self.size() { 0 } else { self.tm.s };
            }
        }
    }
    /// Un mot de code.
    fn fetch(&mut self) {
        if self.tm.prefetch {
            // Au moins un cycle, et jusqu'à ce que le mot soit prêt ; la place se libère au début.
            if self.ready > 0 {
                if self.ready == self.size() {
                    self.left = self.tm.s;
                }
                self.ready -= 1;
                self.pass(1);
            } else {
                while self.ready == 0 {
                    self.pass(1);
                }
                self.ready -= 1;
            }
            return;
        }
        self.cycles += if self.nonseq && self.tm.rom { self.tm.n } else { self.tm.s };
        self.nonseq = false;
    }
    fn idle(&mut self, n: u32) {
        self.pass(n);
        self.nonseq = true;
    }
    /// Accès aux données : `n` mots ; `idle` cycles internes après.
    fn data(&mut self, a: u32, wide: bool, n: u32, idle: u32) {
        let w = self.wait[(a >> 24) as usize];
        let (first, seq) = if wide { (w[2], w[3]) } else { (w[0], w[1]) };
        let d = first as u32 + (n - 1) * seq as u32;
        if self.tm.prefetch && (8..16).contains(&(a >> 24)) {
            // Coupé au dernier cycle d'un demi-mot : un cycle perdu.
            let half = if self.thumb { self.tm.s } else { self.tm.s / 2 };
            if self.left != 0 && self.left % half == 1 % half {
                self.cycles += 1;
            }
            self.cycles += d + idle;
            self.ready = 0;
            self.left = self.tm.n;
            return;
        }
        self.pass(d + idle);
        self.nonseq = true;
    }
}

fn mul_cycles(v: u32, signed: bool) -> u32 {
    for m in 1..4 {
        let top = v >> (8 * m);
        if top == 0 || signed && top == !0 >> (8 * m) {
            return m;
        }
    }
    4
}

pub fn step<B: Traced>(cpu: &mut Arm, bus: &mut B, c: &mut Clock) {
    if c.jump {
        c.jump = false;
        c.cycles += c.tm.n + c.tm.s;
        c.nonseq = false;
        if c.tm.prefetch {
            c.ready = 0;
            c.left = c.tm.s;
        }
    }
    let pc = cpu.r[15];
    let thumb = cpu.t != 0;
    let w = bus.fetch(pc, thumb);
    let i = if thumb { decode::thumb(w, false) } else { decode::arm(w, false) };
    bus.data().clear();
    let done = i.cond == 14 || cpu.cond(i.cond);
    let rs = match i.kind {
        Kind::Mul { rs, .. } | Kind::MulLong { rs, .. } => cpu.r[rs as usize],
        _ => 0,
    };
    cpu.exec(bus, i, pc);
    c.fetch();
    if !done {
        return;
    }
    match i.kind {
        Kind::Alu { op2: Op2::RegSh(..), .. } => c.idle(1),
        Kind::Mul { acc, .. } => c.idle(mul_cycles(rs, true) + acc as u32),
        Kind::MulLong { signed, acc, .. } => c.idle(mul_cycles(rs, signed) + 1 + acc as u32),
        Kind::Mem { load, .. } => {
            let (a, s) = bus.data()[0];
            c.data(a, s == 4, 1, load as u32);
        }
        Kind::Multi { load, .. } => {
            let a = bus.data()[0].0;
            let n = bus.data().len() as u32;
            c.data(a, true, n, load as u32);
        }
        Kind::Swp { byte, .. } => {
            let a = bus.data()[0].0;
            c.data(a, !byte, 1, 0);
            c.data(a, !byte, 1, 1);
        }
        _ => {}
    }
    let jump = match i.kind {
        Kind::B { .. } | Kind::Bx { .. } | Kind::BlLo { .. } | Kind::Swi | Kind::Undef => true,
        Kind::Alu { op, rd, .. } => rd == 15 && !op.is_test(),
        Kind::Mem { load, rd, .. } => load && rd == 15,
        Kind::Multi { load, list, .. } => load && (list & 0x8000 != 0 || list == 0),
        Kind::Swp { rd, .. } => rd == 15,
        _ => false,
    };
    c.jump = jump;
}
