//! Interpréteur de référence du microcode (essais) : quatre fils, une composante à la fois.
use super::isa::*;
use super::*;

struct Ex<'a> {
    c: &'a mut Ctx,
    p: &'a Program,
    m: V,
    /// Fils encore dans la boucle, et pas passés au tour suivant.
    live: V,
    broke: V,
    stack: Vec<V>,
    ar: [V; 4],
    pv: [V; 4],
    ps: V,
    pred: V,
    steps: u32,
}

fn and(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] & b[i])
}
fn andn(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] & !b[i])
}

pub fn run(c: &mut Ctx, p: &Program) {
    let m = c.mask;
    let mut e = Ex { c, p, m, live: ONES, broke: [0; 4], stack: Vec::new(), ar: [[0; 4]; 4], pv: [[0; 4]; 4], ps: [0; 4], pred: ONES, steps: 0 };
    e.block(0);
}

/// Résultat d'une opération non réductrice (bits).
pub fn alu(op: u32, a: u32, b: u32, c: u32) -> u32 {
    let (x, y, z) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
    // Zéro fois n'importe quoi vaut zéro (règle DX9).
    let mul = |x: f32, y: f32| if x == 0.0 || y == 0.0 { 0.0 } else { x * y };
    let t = |v: bool| if v { 1f32.to_bits() } else { 0 };
    let i = |v: bool| if v { u32::MAX } else { 0 };
    let (sa, sb) = (a as i32, b as i32);
    match op {
        0x00 => (x + y).to_bits(),
        0x01 => mul(x, y).to_bits(),
        0x02 => (x * y).to_bits(),
        0x03 | 0x05 => if x >= y { a } else { b },
        0x04 | 0x06 => if x < y { a } else { b },
        0x08 => t(x == y),
        0x09 => t(x > y),
        0x0A => t(x >= y),
        0x0B => t(x != y),
        0x0C => i(x == y),
        0x0D => i(x > y),
        0x0E => i(x >= y),
        0x0F => i(x != y),
        0x10 => (x - x.floor()).to_bits(),
        0x11 => x.trunc().to_bits(),
        0x12 => x.ceil().to_bits(),
        0x13 => x.round_ties_even().to_bits(),
        0x14 => x.floor().to_bits(),
        0x18 => {
            let v = sa.clamp(-256, 255);
            v as u32
        }
        0x19 => a,
        0x30 => a & b,
        0x31 => a | b,
        0x32 => a ^ b,
        0x33 => !a,
        0x34 => a.wrapping_add(b),
        0x35 => a.wrapping_sub(b),
        0x36 => sa.max(sb) as u32,
        0x37 => sa.min(sb) as u32,
        0x38 => a.max(b),
        0x39 => a.min(b),
        0x3A => i(a == b),
        0x3B => i(sa > sb),
        0x3C => i(sa >= sb),
        0x3D => i(a != b),
        0x3E => i(a > b),
        0x3F => i(a >= b),
        0x1010..=0x1013 => {
            let v = mul(x, y) + z;
            (v * [1.0, 2.0, 4.0, 0.5][(op & 3) as usize]).to_bits()
        }
        0x1014..=0x1017 => {
            let v = x * y + z;
            (v * [1.0, 2.0, 4.0, 0.5][(op & 3) as usize]).to_bits()
        }
        0x1018 => if x == 0.0 { b } else { c },
        0x1019 => if x > 0.0 { b } else { c },
        0x101A => if x >= 0.0 { b } else { c },
        0x101C => if a == 0 { b } else { c },
        0x101D => if sa > 0 { b } else { c },
        0x101E => if sa >= 0 { b } else { c },
        // MUL_LIT (src0 × src1, gardé par src2).
        0x100C..=0x100F => {
            let bad = y == f32::MIN || y == f32::NEG_INFINITY || y.is_nan() || z <= 0.0 || z.is_nan();
            let v = if bad { f32::MIN } else { mul(x, y) };
            (v * [1.0, 2.0, 4.0, 0.5][(op & 3) as usize]).to_bits()
        }
        _ => math(op, a, b),
    }
}

/// Prédicat (PRED_SET*, KILL*) : condition.
pub fn test(op: u32, a: u32, b: u32) -> bool {
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    match op {
        0x1E | 0x40 => a > b,
        0x1F | 0x41 => a >= b,
        0x20 | 0x2C | 0x28 => x == y,
        0x21 | 0x2D | 0x29 => x > y,
        0x22 | 0x2E | 0x2A => x >= y,
        0x23 | 0x2F | 0x2B => x != y,
        0x24 => x == 1.0,
        0x25 => x <= y,
        0x26 => false,
        0x27 => x == 0.0,
        0x42 | 0x46 | 0x4A => a == b,
        0x43 | 0x47 | 0x4B => a as i32 > b as i32,
        0x44 | 0x48 | 0x4C => a as i32 >= b as i32,
        0x45 | 0x49 | 0x4D => a != b,
        0x4E => (a as i32) < b as i32,
        _ => a as i32 <= b as i32,
    }
}
pub fn is_pred(op: u32) -> bool {
    matches!(op, 0x1E..=0x2B | 0x42..=0x45 | 0x4A..=0x4F)
}
pub fn is_kill(op: u32) -> bool {
    matches!(op, 0x2C..=0x2F | 0x40 | 0x41 | 0x46..=0x49)
}
pub fn is_dot(op: u32) -> bool {
    matches!(op, 0x50 | 0x51)
}
/// Le résultat est un flottant (modificateurs de sortie).
pub fn is_float(op: u32) -> bool {
    matches!(op, 0x00..=0x06 | 0x08..=0x0B | 0x10..=0x14 | 0x19 | 0x50..=0x53 | 0x61..=0x6A | 0x6C..=0x6F | 0x100C..=0x101A)
}

impl Ex<'_> {
    fn src(&self, o: &Alu, s: &Src, g: &Group) -> V {
        let ar = |k: usize| self.ar[(o.index & 3) as usize][k] as i32;
        let ch = s.chan as usize;
        let v: V = match s.sel {
            0..=127 if s.rel => std::array::from_fn(|k| self.c.gpr[((s.sel as i32 + ar(k)).clamp(0, 127)) as usize][ch][k]),
            0..=127 => self.c.gpr[s.sel as usize][ch],
            248 => [0; 4],
            249 => [1f32.to_bits(); 4],
            250 => [1; 4],
            251 => ONES,
            252 => [0.5f32.to_bits(); 4],
            253 => [g.lit[ch]; 4],
            254 => self.pv[ch],
            255 => self.ps,
            256..=511 => {
                let at = |i: i32| unsafe { *self.c.cfile.add(i.clamp(0, 255) as usize * 4 + ch) };
                if s.rel {
                    std::array::from_fn(|k| at(s.sel as i32 - 256 + ar(k)))
                } else {
                    [at(s.sel as i32 - 256); 4]
                }
            }
            0x1_0000.. => {
                let (bank, idx) = ((s.sel >> 12 & 15) as usize, s.sel & 0xFFF);
                let at = |i: i32| {
                    let p = self.c.blocks[bank];
                    if p.is_null() { 0 } else { unsafe { *p.add(i.clamp(0, 4095) as usize * 4 + ch) } }
                };
                if s.rel {
                    std::array::from_fn(|k| at(idx as i32 + ar(k)))
                } else {
                    [at(idx as i32); 4]
                }
            }
            _ => [0; 4],
        };
        v.map(|x| {
            let x = if s.abs { x & 0x7FFF_FFFF } else { x };
            if s.neg { x ^ 0x8000_0000 } else { x }
        })
    }

    fn group(&mut self, g: &Group, next: &mut Option<V>) {
        let (mut pv, mut ps, mut ar) = (self.pv, self.ps, self.ar);
        let mut pred = self.pred;
        let mut writes: Vec<(u32, bool, u32, usize, V, V)> = Vec::new();
        let srcs: Vec<[V; 3]> = g.ops.iter().map(|o| std::array::from_fn(|i| self.src(o, &o.src[i], g))).collect();
        // Réductions : résultat commun aux quatre composantes.
        let vec_ops: Vec<usize> = (0..g.ops.len()).filter(|&i| !g.ops[i].trans).collect();
        for (i, o) in g.ops.iter().enumerate() {
            let s = &srcs[i];
            let lane_mask = match o.pred {
                2 => andn(self.m, self.pred),
                3 => and(self.m, self.pred),
                _ => self.m,
            };
            let mut r: V = if is_dot(o.op) || o.op == 0x53 {
                std::array::from_fn(|k| {
                    let mut t = if o.op == 0x53 { f32::NEG_INFINITY } else { 0.0f32 };
                    for &j in vec_ops.iter().filter(|&&j| g.ops[j].op == o.op) {
                        let (a, b) = (f32::from_bits(srcs[j][0][k]), f32::from_bits(srcs[j][1][k]));
                        t = match o.op {
                            0x53 => if a >= t { a } else { t },
                            0x50 => t + if a == 0.0 || b == 0.0 { 0.0 } else { a * b },
                            _ => t + a * b,
                        };
                    }
                    t.to_bits()
                })
            } else if o.op == 0x52 {
                let by = |c: u32| vec_ops.iter().find(|&&j| g.ops[j].chan == c).map_or([0; 4], |&j| srcs[j][0]);
                let (x, y, z) = (by(2), by(3), by(0));
                std::array::from_fn(|k| cube(f32::from_bits(x[k]), f32::from_bits(y[k]), f32::from_bits(z[k]))[o.chan as usize].to_bits())
            } else if is_pred(o.op) || is_kill(o.op) {
                let t: V = std::array::from_fn(|k| if test(o.op, s[0][k], s[1][k]) { u32::MAX } else { 0 });
                if is_kill(o.op) {
                    let k = and(t, lane_mask);
                    self.c.killed = std::array::from_fn(|i| self.c.killed[i] | k[i]);
                    std::array::from_fn(|k| if t[k] != 0 { 1f32.to_bits() } else { 0 })
                } else {
                    if o.update_pred {
                        pred = t;
                    }
                    if o.update_exec {
                        *next = Some(and(self.m, t));
                    }
                    let one = if o.op >= 0x42 || o.op < 0x20 { 1 } else { 1f32.to_bits() };
                    std::array::from_fn(|k| if t[k] != 0 { 0 } else { one })
                }
            } else {
                std::array::from_fn(|k| alu(o.op, s[0][k], s[1][k], s[2][k]))
            };
            if is_float(o.op) {
                r = r.map(|v| {
                    let mut f = f32::from_bits(v);
                    if o.op < OP3 && o.omod != 0 && o.op != 0x52 {
                        f *= [1.0, 2.0, 4.0, 0.5][o.omod as usize];
                    }
                    if o.clamp && !(o.op == 0x52 && o.chan == 3) {
                        f = if f >= 0.0 { f } else { 0.0 };
                        f = if f < 1.0 { f } else { 1.0 };
                    } else if o.op >= OP3 || o.omod == 0 || o.op == 0x52 {
                        return v;
                    }
                    f.to_bits()
                });
            }
            if matches!(o.op, 0x15 | 0x16 | 0x18 | 0x60) {
                let v: V = std::array::from_fn(|k| if o.op == 0x18 || o.op == 0x60 { (s[0][k] as i32).clamp(-256, 255) as u32 } else { math(o.op, s[0][k], 0) });
                r = v;
                if o.op != 0x60 {
                    ar[o.chan as usize] = v;
                }
            }
            if o.trans {
                ps = r;
            } else {
                pv[o.chan as usize] = r;
            }
            if o.write {
                writes.push((o.dst, o.dst_rel, o.index, o.chan as usize, r, lane_mask));
            }
        }
        for (d, rel, idx, ch, r, m) in writes {
            for k in 0..4 {
                if m[k] != 0 {
                    let d = if rel { (d as i32 + self.ar[(idx & 3) as usize][k] as i32).clamp(0, 127) as usize } else { d as usize };
                    self.c.gpr[d][ch][k] = r[k];
                }
            }
        }
        (self.pv, self.ps, self.ar, self.pred) = (pv, ps, ar, pred);
    }

    fn write(&mut self, dst: u32, sel: [u32; 4], v: [V; 4], one: u32) {
        for i in 0..4 {
            let x = match sel[i] {
                s @ 0..=3 => v[s as usize],
                4 => [0; 4],
                5 => [one; 4],
                _ => continue,
            };
            for k in 0..4 {
                if self.m[k] != 0 {
                    self.c.gpr[dst as usize][i][k] = x[k];
                }
            }
        }
    }

    fn top(&self) -> V {
        self.stack.last().copied().unwrap_or(ONES)
    }
    fn pop(&mut self, n: u32) {
        for _ in 0..n {
            let t = self.stack.pop().unwrap_or(ONES);
            self.m = and(t, self.live);
        }
    }

    /// Exécute depuis `i` jusqu'à la fin, un retour ou la fin de boucle ; rend l'indice suivant.
    fn block(&mut self, mut i: usize) -> usize {
        while i < self.p.cf.len() {
            self.steps += 1;
            match &self.p.cf[i] {
                Cf::Alu { groups, push, pops, kind } => {
                    if *push {
                        self.stack.push(self.m);
                    }
                    // PV, PS, AR et le prédicat ne passent pas une limite de clause.
                    (self.pv, self.ps, self.ar, self.pred) = ([[0; 4]; 4], [0; 4], [[0; 4]; 4], ONES);
                    let mut next = None;
                    for g in groups {
                        self.group(g, &mut next);
                    }
                    let before = self.m;
                    if let Some(n) = next {
                        self.m = n;
                    }
                    match kind {
                        13 | 14 => {
                            let gone = andn(before, self.m);
                            self.live = andn(self.live, gone);
                            if *kind == 14 {
                                self.broke = std::array::from_fn(|k| self.broke[k] | gone[k]);
                            }
                        }
                        15 => self.m = and(andn(self.top(), self.m), self.live),
                        _ => {}
                    }
                    self.pop(*pops);
                }
                Cf::Fetch(v) => {
                    for f in v {
                        match f {
                            Fetch::Tex(t) => {
                                self.c.tin = std::array::from_fn(|k| match t.src_sel[k] {
                                    s @ 0..=3 => self.c.gpr[t.src as usize][s as usize],
                                    5 => [1f32.to_bits(); 4],
                                    _ => [0; 4],
                                });
                                tex_op(self.c, t);
                                if !matches!(t.op, 0x0B | 0x0C) {
                                    let o = self.c.tout;
                                    self.write(t.dst, t.dst_sel, o, 1f32.to_bits());
                                }
                            }
                            Fetch::Vtx(v) => {
                                self.c.tin[0] = self.c.gpr[v.src as usize][v.src_chan as usize];
                                vtx_op(self.c, v);
                                let o = self.c.tout;
                                self.write(v.dst, v.dst_sel, o, if v.num == 1 { 1 } else { 1f32.to_bits() });
                            }
                        }
                    }
                }
                Cf::Export { ty, base, gpr, sel, burst } => {
                    for n in 0..*burst {
                        let src = self.c.gpr[((gpr + n) & 127) as usize];
                        let m = self.m;
                        let Some(d) = target(self.c, *ty, base + n) else { continue };
                        for j in 0..4 {
                            let v = match sel[j] {
                                s @ 0..=3 => src[s as usize],
                                4 => [0; 4],
                                5 => [1f32.to_bits(); 4],
                                _ => continue,
                            };
                            for k in 0..4 {
                                if m[k] != 0 {
                                    d[j][k] = v[k];
                                }
                            }
                        }
                    }
                }
                Cf::Mem { op, base, gpr, mask, burst, elem, .. } => {
                    if *op == 0x26 {
                        for n in 0..*burst {
                            self.c.tin = self.c.gpr[((gpr + n) & 127) as usize];
                            ring_op(self.c, base / 4 + n * (elem + 1) / 4, *mask);
                        }
                    }
                }
                Cf::LoopStart { count, konst } => {
                    let saved = (self.m, self.live, self.broke);
                    let n = if *count { unsafe { *self.c.loops.add(*konst as usize) & 0xFFF } } else { 4096 };
                    self.live = self.m;
                    let mut end = i + 1;
                    let mut alive = self.m;
                    let mut k = 0;
                    loop {
                        if k >= n || alive == [0; 4] || self.steps > 1 << 20 {
                            if k == 0 {
                                end = loop_end(&self.p.cf, i);
                            }
                            break;
                        }
                        self.m = alive;
                        self.live = alive;
                        self.broke = [0; 4];
                        end = self.block(i + 1);
                        // Fils sortis par BREAK : absents de `broke`.
                        alive = andn(alive, self.broke);
                        k += 1;
                    }
                    (self.m, self.live, self.broke) = saved;
                    i = end;
                }
                Cf::LoopEnd => return i,
                Cf::Break => {
                    self.live = andn(self.live, self.m);
                    self.broke = std::array::from_fn(|k| self.broke[k] | self.m[k]);
                    self.m = [0; 4];
                }
                Cf::Continue => {
                    self.live = andn(self.live, self.m);
                    self.m = [0; 4];
                }
                Cf::Push => self.stack.push(self.m),
                Cf::Else { pops } => {
                    self.m = and(andn(self.top(), self.m), self.live);
                    let _ = pops;
                }
                Cf::Pop { pops } => self.pop(*pops),
                Cf::Call(a) => {
                    self.block(*a as usize);
                }
                Cf::Return => return i,
                Cf::Emit { cut, emit } => emit_op(self.c, *cut, *emit, self.m),
                Cf::Kill => {
                    let m = self.m;
                    self.c.killed = std::array::from_fn(|k| self.c.killed[k] | m[k]);
                }
                Cf::Nop | Cf::Jump | Cf::CallFs => {}
            }
            i += 1;
        }
        i
    }
}

fn loop_end(cf: &[Cf], i: usize) -> usize {
    let mut d = 0;
    for (k, c) in cf.iter().enumerate().skip(i) {
        match c {
            Cf::LoopStart { .. } => d += 1,
            Cf::LoopEnd => {
                d -= 1;
                if d == 0 {
                    return k;
                }
            }
            _ => {}
        }
    }
    cf.len()
}

/// Destination d'un export : (position, paramètre, couleur, profondeur).
pub fn target(c: &mut Ctx, ty: u32, base: u32) -> Option<&mut [V; 4]> {
    match (ty, base) {
        (0, 0..=7) => Some(&mut c.color[base as usize]),
        (0, 61) => Some(&mut c.depth),
        (1, 60..=63) => Some(&mut c.pos[base as usize - 60]),
        (2, 0..=31) => Some(&mut c.param[base as usize]),
        _ => None,
    }
}

/// CUBE : (T, S, 2 × axe majeur, face), dans l'ordre x, y, z, w du résultat.
pub fn cube(x: f32, y: f32, z: f32) -> [f32; 4] {
    let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
    if az >= ax && az >= ay {
        [-y, if z < 0.0 { -x } else { x }, 2.0 * z, if z < 0.0 { 5.0 } else { 4.0 }]
    } else if ay >= ax {
        [if y < 0.0 { -z } else { z }, x, 2.0 * y, if y < 0.0 { 3.0 } else { 2.0 }]
    } else {
        [-y, if x < 0.0 { z } else { -z }, 2.0 * x, if x < 0.0 { 1.0 } else { 0.0 }]
    }
}
