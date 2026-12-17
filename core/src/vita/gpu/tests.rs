//! Scènes au hasard exécutées par le dessin logiciel et par le processeur graphique, mémoire des images comparée
//! en entier (octets hors de l'image compris). Sans processeur graphique, les essais sont sautés.
//!
//! Les sommets sont sur une grille de 1/16 de pixel : la couverture ne dépend pas de la précision du matériel.
//! Tolérances, par famille :
//! - `unis` (couleurs unies, tests de profondeur et de stencil, masques, découpe, ordres des composantes, images
//!   en lignes, en pavés, entrelacées), `textures_proches` (plus proche voisin, modes d'adresse, niveaux),
//!   `programmes` (programmes au hasard, abandon de pixels, profondeur écrite, mélange programmé), `memoire`
//!   (écritures du programme entre les dessins, texture prise d'une image dessinée), `echelle` : aucune
//!   différence admise ;
//! - `degrades` (interpolation avec perspective) : flottants 32 bits du matériel contre plans en 64 bits : 1 ;
//! - `melange` : mélange fait par le matériel, arrondi au plus proche contre arrondi vers le haut à mi-chemin : 1 ;
//! - `textures_lineaires` : poids du matériel sur 8 bits (1/256 de texel) contre flottants : l'écart atteint
//!   255/512 avant arrondi, donc 1, et 2 quand les deux arrondis s'ajoutent (compté et borné, voir l'essai).
use super::*;
use crate::arm7::tests::Rng;
use crate::vita::gxp::{self, Gxp, Input};
use crate::vita::raster::{self, Blend, DepthBuf, Fragment, Stencil, Vert, VARS};
use crate::vita::tex::{Level, T_LINEAR};
use crate::vita::usse::{A, Bank, C, Op, Opnd, Program, Ty, U};
use crate::vita::{MAIN_BASE, Vita};

const FB: u32 = MAIN_BASE + 0x10_0000;
const FB2: u32 = MAIN_BASE + 0x20_0000;
const FILE: u32 = MAIN_BASE + 0x30_0000;

#[derive(Default, Clone, Copy, Debug)]
struct Stat {
    px: u64,
    diff: u64,
    over1: u64,
    max: u32,
}
impl Stat {
    fn add(&mut self, a: &[u8], b: &[u8]) {
        assert_eq!(a.len(), b.len());
        for (p, q) in a.chunks(4).zip(b.chunks(4)) {
            let m = p.iter().zip(q).map(|(x, y)| x.abs_diff(*y) as u32).max().unwrap();
            self.px += 1;
            self.diff += (m > 0) as u64;
            self.over1 += (m > 1) as u64;
            self.max = self.max.max(m);
        }
    }
}

struct Scene {
    t: Target,
    init: Vec<u8>,
    flushes: Vec<Vec<Draw>>,
    z: f32,
    s: u8,
    /// Écritures du programme après le vidage donné : x, y, mot.
    pokes: Vec<(usize, u32, u32, u32)>,
}

struct Rig {
    v: Box<Vita>,
    g: Box<Gpu>,
    r: Rng,
    next: u64,
}

fn rig(fault: u32) -> Option<Rig> {
    let v = Vita::empty(None).unwrap();
    match Gpu::new(v.mem, None, &Opts { fault, ..Default::default() }) {
        Ok(g) => Some(Rig { v, g, r: Rng(7), next: 0 }),
        Err(e) => {
            println!("pas de processeur graphique ({e}) : essai sauté");
            None
        }
    }
}

fn reg(bank: Bank, num: u32) -> Opnd {
    Opnd { bank, num, ty: Ty::F32, swz: [0, 1, 2, 3], neg: false, abs: false }
}
fn alu(op: A, d: Opnd, a: Opnd, b: Opnd) -> Op {
    Op { pred: 0, u: U::Alu { op, d, mask: 15, s: [a, b, b], n: 4 } }
}
fn mov(d: Opnd, s: Opnd) -> Op {
    alu(A::Mov, d, s, s)
}
const NOBLEND: Blend = Blend { on: false, mask: 15, color: 0, alpha: 0, src: 1, dst: 0, asrc: 1, adst: 0 };

impl Rig {
    fn n(&mut self, n: u32) -> u32 {
        self.r.below(n)
    }
    fn of<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.r.below(v.len() as u32) as usize]
    }

    // --- Programmes ---

    fn gxp(&mut self, flags: u32, ops: Vec<Op>, inputs: Vec<Input>) -> Arc<Gxp> {
        let mut p = Program { ops, ..Default::default() };
        for i in 0..p.ops.len() {
            if let U::Branch(t) = p.ops[i].u {
                p.labels.insert(t);
            }
        }
        p.masked = !p.labels.is_empty() || p.ops.iter().any(|o| o.pred != 0);
        p.kills = p.ops.iter().any(|o| matches!(o.u, U::Kill));
        p.derivatives = p.ops.iter().any(|o| matches!(o.u, U::Sample { .. }));
        self.next += 1;
        Arc::new(Gxp {
            addr: 0,
            hash: 0x7E57_0000_0000_0000 | self.next,
            flags: flags | gxp::FRAGMENT | if p.kills { gxp::DISCARD } else { 0 },
            params: Vec::new(),
            containers: Vec::new(),
            literals: Vec::new(),
            ubufs: Vec::new(),
            samplers: vec![(8, 0)],
            buffer_flags: 0,
            default_size: 0,
            sa_count: 16,
            untyped: 0,
            literal_data: 0,
            primary: p,
            secondary: Program::default(),
            has_secondary: false,
            outputs: Vec::new(),
            inputs,
            out_ty: 0,
            out_comps: 4,
            index_pa: 0,
            instance_pa: 0,
        })
    }
    fn frag(&mut self, g: Arc<Gxp>, ty: u32, blend: Blend) -> Arc<Fragment> {
        let run = self.v.gxm.compile(g.hash, &g.primary).unwrap();
        Arc::new(Fragment { gxp: g, run: Some(run), blend, ty })
    }
    /// Couleur des quatre premiers registres secondaires.
    fn p_uni(&mut self) -> Arc<Gxp> {
        self.gxp(0, vec![mov(reg(Bank::Pa, 0), reg(Bank::Sa, 0))], Vec::new())
    }
    /// Couleur interpolée.
    fn p_grad(&mut self) -> Arc<Gxp> {
        self.gxp(0, Vec::new(), vec![Input::Var { src: 1, comps: 4, ty: Ty::F32, pa: 0 }])
    }
    /// Texture lue d'avance (sortie en octets).
    fn p_tex(&mut self, proj: u8) -> Arc<Gxp> {
        self.gxp(0, Vec::new(), vec![Input::Tex { coord: 4, proj, unit: 0, fmt: 1, pa: 0 }])
    }
    /// Texture lue par le programme.
    fn p_sample(&mut self) -> Arc<Gxp> {
        let d = Opnd { ty: Ty::U8, ..reg(Bank::Pa, 0) };
        let s = U::Sample { d, coord: reg(Bank::Pa, 4), dim: 2, sampler: reg(Bank::Sa, 8), lod: 0, extra: reg(Bank::Pa, 4), fmt: 0 };
        self.gxp(0, vec![Op { pred: 0, u: s }], vec![Input::Var { src: 4, comps: 2, ty: Ty::F32, pa: 4 }])
    }
    /// Texture (flottants) fois couleur interpolée.
    fn p_tint(&mut self) -> Arc<Gxp> {
        let ops = vec![alu(A::Mul, reg(Bank::Pa, 0), reg(Bank::Pa, 0), reg(Bank::Pa, 4))];
        self.gxp(0, ops, vec![Input::Var { src: 1, comps: 4, ty: Ty::F32, pa: 0 }, Input::Tex { coord: 4, proj: 0, unit: 0, fmt: 3, pa: 4 }])
    }
    /// Pixel abandonné si le rouge est sous le seuil (registre secondaire 0).
    fn p_kill(&mut self) -> Arc<Gxp> {
        let t = U::Test { p: 0, op: A::Mov, cmp: C::Lt, a: reg(Bank::Pa, 0), b: reg(Bank::Sa, 0), sub: true, comp: 0, int: 0 };
        self.gxp(0, vec![Op { pred: 0, u: t }, Op { pred: 1, u: U::Kill }], vec![Input::Var { src: 1, comps: 4, ty: Ty::F32, pa: 0 }])
    }
    /// Profondeur écrite par le programme (registre secondaire 4).
    fn p_depth(&mut self) -> Arc<Gxp> {
        self.gxp(gxp::DEPTH, vec![mov(reg(Bank::Pa, 0), reg(Bank::Sa, 0)), Op { pred: 0, u: U::Depth(reg(Bank::Sa, 4)) }], Vec::new())
    }
    /// Mélange programmé : rouge et bleu de l'image échangés, alpha du registre secondaire 0.
    fn p_native(&mut self) -> Arc<Gxp> {
        let o = Opnd { ty: Ty::U8, ..reg(Bank::Out, 0) };
        let a = U::Alu { op: A::Mov, d: o, mask: 7, s: [Opnd { swz: [2, 1, 0, 3], ..o }; 3], n: 4 };
        let b = U::Alu { op: A::Mov, d: o, mask: 8, s: [Opnd { ty: Ty::U8, ..reg(Bank::Sa, 0) }; 3], n: 4 };
        self.gxp(gxp::NATIVE, vec![Op { pred: 0, u: a }, Op { pred: 0, u: b }], Vec::new())
    }
    fn src(&mut self) -> Opnd {
        let (bank, num) = match self.n(4) {
            0 => (Bank::Sa, 4 * self.n(4)),
            1 => (Bank::Pa, 0),
            _ => (Bank::Temp, 4 * self.n(4)),
        };
        let swz = std::array::from_fn(|_| if self.n(8) == 0 { self.of(&[4u8, 5, 7]) } else { self.n(4) as u8 });
        Opnd { bank, num, ty: Ty::F32, swz, neg: self.n(4) == 0, abs: self.n(6) == 0 }
    }
    fn dst(&mut self) -> Opnd {
        if self.n(3) == 0 { reg(Bank::Pa, 0) } else { reg(Bank::Temp, 4 * self.n(4)) }
    }
    /// Programme au hasard sur des registres initialisés ; sortie convertie en octets par le programme.
    fn p_rand(&mut self) -> Arc<Gxp> {
        let mut ops: Vec<Op> = (0..4).map(|i| mov(reg(Bank::Temp, 4 * i), reg(Bank::Sa, 4 * i))).collect();
        ops.push(mov(reg(Bank::Pa, 0), reg(Bank::Sa, 0)));
        let n = 2 + self.n(7) as usize;
        let mut tested = false;
        for _ in 0..n {
            let cmp = self.of(&[C::Ne, C::Lt, C::Gt, C::Eq, C::Le, C::Ge]);
            let mut pred = if tested && self.n(3) == 0 { self.of(&[1u8, 2, 5, 6]) } else { 0 };
            let u = match self.n(12) {
                0..=6 => U::Alu { op: self.of(&[A::Mov, A::Mul, A::Add, A::Mad, A::Min, A::Max, A::Frc, A::Dp, A::SubFlr]), d: self.dst(), mask: 1 + self.n(15) as u8, s: [self.src(), self.src(), self.src()], n: 3 + self.n(2) as u8 },
                7 | 8 => U::Cond { cmp, d: self.dst(), mask: 1 + self.n(15) as u8, t: self.src(), a: self.src(), b: self.src() },
                9 | 10 => {
                    tested = true;
                    U::Test { p: self.n(2) as u8, op: A::Mov, cmp, a: self.src(), b: self.src(), sub: true, comp: self.n(4) as u8, int: 0 }
                }
                _ if tested => {
                    pred = self.of(&[1u8, 2, 5, 6]);
                    U::Kill
                }
                _ => U::Nop,
            };
            ops.push(Op { pred, u });
        }
        // Un saut en avant de temps en temps.
        if self.n(3) == 0 {
            let i = 5 + self.n(n as u32) as usize;
            let t = i + 1 + self.n((5 + n - i) as u32) as usize;
            ops[i] = Op { pred: self.of(&[0u8, 1, 2, 5, 6]), u: U::Branch(t) };
        }
        let d = Opnd { ty: Ty::U8, ..reg(Bank::Pa, 0) };
        ops.push(Op { pred: 0, u: U::Pack { d, mask: 15, s: reg(Bank::Pa, 0), s2: reg(Bank::Pa, 2), scale: true } });
        self.gxp(0, ops, Vec::new())
    }

    // --- Scènes ---

    fn target(&mut self) -> Target {
        let (layout, stride, w, h) = self.of(&[(0, 104, 100, 60), (0, 64, 64, 48), (1, 96, 96, 64), (2, 64, 64, 64)]);
        Target { mem: self.v.mem, color: FB, format: self.n(4) << 20, layout, stride, w, h }
    }
    fn scene(&mut self, t: Target) -> Scene {
        let n = span(t.layout, t.stride, t.w as u32, t.h as u32);
        let init = (0..n).map(|_| self.r.u32() as u8).collect();
        Scene { t, init, flushes: Vec::new(), z: self.n(17) as f32 / 16.0, s: self.r.u32() as u8, pokes: Vec::new() }
    }
    fn col(&mut self) -> [f32; 4] {
        std::array::from_fn(|_| self.n(256) as f32 / 255.0)
    }
    fn sa_col(&mut self) -> Vec<u32> {
        let mut v: Vec<u32> = self.col().iter().map(|x| x.to_bits()).collect();
        v.resize(16, 0);
        v
    }
    fn draw(&mut self, t: &Target, frag: Option<Arc<Fragment>>, sa: Vec<u32>, tris: Vec<[Vert; 3]>) -> Draw {
        let stencil = Stencil { func: 7, fail: 0, zfail: 0, pass: 0, cmask: 255, wmask: 255, reference: 0 };
        Draw { frag, sa, samplers: Vec::new(), tris, depth_func: 7, depth_write: false, bias: 0.0, stencil, clip: [0, 0, t.w, t.h], verify: false }
    }
    /// Tests de profondeur et de stencil, découpe.
    fn tests(&mut self, t: &Target, d: &mut Draw) {
        if self.n(2) == 0 {
            d.depth_func = self.n(8);
            d.depth_write = self.n(2) == 0;
        }
        if self.n(3) == 0 {
            let m = [255u8, 15, 0xF0, 0x81];
            d.stencil = Stencil { func: self.n(8), fail: self.n(8), zfail: self.n(8), pass: self.n(8), cmask: self.of(&m), wmask: self.of(&m), reference: self.r.u32() as u8 };
        }
        if self.n(3) == 0 {
            let (x0, y0) = (self.n(t.w as u32) as i32, self.n(t.h as u32) as i32);
            d.clip = [x0, y0, x0 + 1 + self.n((t.w - x0) as u32) as i32, y0 + 1 + self.n((t.h - y0) as u32) as i32];
        }
    }
    /// Triangles au hasard (grille de 1/16), profondeur constante par triangle ; couleurs et coordonnées de texture.
    fn tris(&mut self, t: &Target, n: usize, persp: bool, flat: bool) -> Vec<[Vert; 3]> {
        (0..n)
            .map(|_| {
                let z = self.n(17) as f32 / 16.0;
                let c = self.col();
                std::array::from_fn(|_| {
                    let mut v = Vert { pos: [0.0, 0.0, z, 1.0], v: [[0.0; 4]; VARS] };
                    v.pos[0] = self.n((t.w as u32 + 32) * 16) as f32 / 16.0 - 16.0;
                    v.pos[1] = self.n((t.h as u32 + 32) * 16) as f32 / 16.0 - 16.0;
                    if persp {
                        v.pos[3] = 0.25 + self.n(8) as f32 / 8.0;
                    }
                    v.v[1] = if flat { c } else { self.col() };
                    v.v[4] = [self.n(49) as f32 / 16.0 - 1.0, self.n(49) as f32 / 16.0 - 1.0, 0.0, 0.5 + self.n(9) as f32 / 8.0];
                    v
                })
            })
            .collect()
    }
    /// Rectangle sur des pixels entiers : deux triangles ; coordonnées de texture de (u0, v0) à (u1, v1).
    fn quad(&mut self, r: [i32; 4], z: f32, c: [f32; 4], uv: [f32; 4]) -> Vec<[Vert; 3]> {
        let p = |x: i32, y: i32| {
            let mut v = Vert { pos: [x as f32, y as f32, z, 1.0], v: [[0.0; 4]; VARS] };
            v.v[1] = c;
            v.v[4] = [if x == r[0] { uv[0] } else { uv[2] }, if y == r[1] { uv[1] } else { uv[3] }, 0.0, 1.0];
            v
        };
        vec![[p(r[0], r[1]), p(r[2], r[1]), p(r[0], r[3])], [p(r[2], r[1]), p(r[2], r[3]), p(r[0], r[3])]]
    }
    fn rect(&mut self, t: &Target) -> [i32; 4] {
        if self.n(4) == 0 {
            return [-(self.n(3) as i32), -(self.n(2) as i32), t.w + self.n(3) as i32, t.h + self.n(2) as i32];
        }
        let (x0, y0) = (self.n(t.w as u32 - 8) as i32 - 4, self.n(t.h as u32 - 8) as i32 - 4);
        [x0, y0, x0 + 4 + self.n(t.w as u32) as i32, y0 + 4 + self.n(t.h as u32) as i32]
    }
    fn image(&mut self, w: u32, h: u32) -> Level {
        Level { w, h, t: Texels::U8((0..w * h).map(|_| self.r.u32()).collect()) }
    }
    fn sampler(&mut self, levels: Vec<Level>, linear: bool) -> Sampler {
        let img = Image { faces: vec![levels], unknown: false };
        Sampler { img: Arc::new(img), u_mode: self.n(5), v_mode: self.n(5), mag: linear, min: linear, mip: false, mip_linear: false, bias: 0.0, gamma: false, fb: 0, words: TexWords([0; 4]) }
    }

    fn run(&mut self, sc: &Scene, gpu: bool) -> Result<Vec<u8>, String> {
        let t = &sc.t;
        let n = span(t.layout, t.stride, t.w as u32, t.h as u32);
        let m = self.v.mem;
        m.slice_mut(t.color, n).copy_from_slice(&sc.init);
        let len = (t.w * t.h) as usize;
        let mut d = DepthBuf { w: t.w, h: t.h, z: vec![sc.z; len], s: vec![sc.s; len] };
        for (i, f) in sc.flushes.iter().enumerate() {
            if !gpu {
                raster::flush(t, &mut d, f, 1);
            } else if !self.g.flush(t, f, &DepthSpec { key: 1, load: false, z: sc.z, s: sc.s, first: i == 0, drop: i + 1 == sc.flushes.len() }) {
                return Err(format!("vidage refusé : {:?}", self.g.notes));
            }
            for p in sc.pokes.iter().filter(|p| p.0 == i) {
                m.w32(t.color + index(t.layout, t.stride, p.1, p.2) * 4, p.3);
            }
        }
        if gpu {
            self.g.end_scene(1, false);
            self.g.need_target(t);
        }
        Ok(m.slice(t.color, n).to_vec())
    }
    fn both(&mut self, sc: &Scene, st: &mut Stat) -> Result<(), String> {
        let a = self.run(sc, false)?;
        let b = self.run(sc, true)?;
        st.add(&a, &b);
        Ok(())
    }
}

type Fam = fn(u32) -> Option<Result<Stat, String>>;

fn unis(fault: u32) -> Option<Result<Stat, String>> {
    let mut g = rig(fault)?;
    let mut st = Stat::default();
    let p = g.p_uni();
    for _ in 0..48 {
        let t = g.target();
        let mut sc = g.scene(t);
        for _ in 0..1 + g.n(3) {
            let mut f = Vec::new();
            for _ in 0..1 + g.n(6) {
                let mask = if g.n(3) == 0 { g.n(16) } else { 15 };
                let fr = if g.n(8) == 0 { None } else { Some(g.frag(p.clone(), 0, Blend { mask, ..NOBLEND })) };
                let (sa, n) = (g.sa_col(), 1 + g.n(4) as usize);
                let tris = g.tris(&t, n, false, true);
                let mut d = g.draw(&t, fr, sa, tris);
                g.tests(&t, &mut d);
                f.push(d);
            }
            sc.flushes.push(f);
        }
        if let Err(e) = g.both(&sc, &mut st) {
            return Some(Err(e));
        }
    }
    Some(Ok(st))
}

fn degrades(fault: u32) -> Option<Result<Stat, String>> {
    let mut g = rig(fault)?;
    let mut st = Stat::default();
    let p = g.p_grad();
    for _ in 0..32 {
        let t = g.target();
        let mut sc = g.scene(t);
        let mut f = Vec::new();
        for _ in 0..1 + g.n(5) {
            let fr = g.frag(p.clone(), 0, NOBLEND);
            let (n, persp) = (1 + g.n(4) as usize, g.n(2) == 0);
            let tris = g.tris(&t, n, persp, false);
            let mut d = g.draw(&t, Some(fr), Vec::new(), tris);
            g.tests(&t, &mut d);
            f.push(d);
        }
        sc.flushes.push(f);
        if let Err(e) = g.both(&sc, &mut st) {
            return Some(Err(e));
        }
    }
    Some(Ok(st))
}

fn melange(fault: u32) -> Option<Result<Stat, String>> {
    let mut g = rig(fault)?;
    let mut st = Stat::default();
    let p = g.p_uni();
    for _ in 0..40 {
        let t = g.target();
        let mut sc = g.scene(t);
        let mut f = Vec::new();
        for _ in 0..1 + g.n(5) {
            let b = Blend { on: true, mask: if g.n(4) == 0 { g.n(16) } else { 15 }, color: 1 + g.n(5), alpha: 1 + g.n(5), src: g.n(11), dst: g.n(11), asrc: g.n(11), adst: g.n(11) };
            let fr = g.frag(p.clone(), 0, b);
            let (sa, n) = (g.sa_col(), 1 + g.n(3) as usize);
            let tris = g.tris(&t, n, false, true);
            let mut d = g.draw(&t, Some(fr), sa, tris);
            g.tests(&t, &mut d);
            f.push(d);
        }
        sc.flushes.push(f);
        if let Err(e) = g.both(&sc, &mut st) {
            return Some(Err(e));
        }
    }
    Some(Ok(st))
}

fn textures_proches(fault: u32) -> Option<Result<Stat, String>> {
    let mut g = rig(fault)?;
    let mut st = Stat::default();
    let (p0, p1) = (g.p_tex(0), g.p_sample());
    for _ in 0..40 {
        let t = g.target();
        let mut sc = g.scene(t);
        let mut f = Vec::new();
        for _ in 0..1 + g.n(4) {
            let (tw, th) = (g.of(&[4u32, 8, 16]), g.of(&[4u32, 8, 16]));
            let mips = g.n(4) == 0;
            // Agrandissement entier (ou réduction de moitié sur le deuxième niveau) : centres des pixels loin
            // des bords des texels.
            let (sx, sy) = if mips { (1, 1) } else { (1 + g.n(3) as i32, 1 + g.n(3) as i32) };
            let (nx, ny) = (1 + g.n(3) as i32, 1 + g.n(3) as i32);
            let (u0, v0) = (g.n(5) as f32 - 2.0, g.n(5) as f32 - 2.0);
            let (x0, y0) = (g.n(t.w as u32) as i32 - 8, g.n(t.h as u32) as i32 - 8);
            let (w, h) = if mips { (tw as i32 / 2 * nx, th as i32 / 2 * ny) } else { (tw as i32 * sx * nx, th as i32 * sy * ny) };
            let mut levels = vec![g.image(tw, th)];
            if mips {
                levels.push(g.image(tw / 2, th / 2));
            }
            let mut s = g.sampler(levels, false);
            s.mip = mips;
            let pp = if g.n(2) == 0 { p0.clone() } else { p1.clone() };
            let fr = g.frag(pp, 9, NOBLEND);
            let tris = g.quad([x0, y0, x0 + w, y0 + h], 0.5, [1.0; 4], [u0, v0, u0 + nx as f32, v0 + ny as f32]);
            let mut d = g.draw(&t, Some(fr), vec![0; 16], tris);
            d.samplers = vec![Some(s)];
            g.tests(&t, &mut d);
            f.push(d);
        }
        sc.flushes.push(f);
        if let Err(e) = g.both(&sc, &mut st) {
            return Some(Err(e));
        }
    }
    Some(Ok(st))
}

fn textures_lineaires(fault: u32) -> Option<Result<Stat, String>> {
    let mut g = rig(fault)?;
    let mut st = Stat::default();
    let ps = [(g.p_tex(0), 9), (g.p_tex(3), 9), (g.p_tint(), 0), (g.p_sample(), 9)];
    for _ in 0..40 {
        let t = g.target();
        let mut sc = g.scene(t);
        let mut f = Vec::new();
        for _ in 0..1 + g.n(4) {
            let (tw, th) = (g.of(&[4u32, 8, 16, 32]), g.of(&[4u32, 8, 16, 32]));
            let lv = vec![g.image(tw, th)];
            let s = g.sampler(lv, true);
            let (p, ty) = ps[g.n(4) as usize].clone();
            let fr = g.frag(p, ty, NOBLEND);
            let (n, persp) = (1 + g.n(3) as usize, g.n(2) == 0);
            let tris = g.tris(&t, n, persp, false);
            let mut d = g.draw(&t, Some(fr), vec![0; 16], tris);
            d.samplers = vec![Some(s)];
            g.tests(&t, &mut d);
            f.push(d);
        }
        sc.flushes.push(f);
        if let Err(e) = g.both(&sc, &mut st) {
            return Some(Err(e));
        }
    }
    Some(Ok(st))
}
fn programmes(fault: u32) -> Option<Result<Stat, String>> {
    let mut g = rig(fault)?;
    let mut st = Stat::default();
    let (pk, pd, pn) = (g.p_kill(), g.p_depth(), g.p_native());
    for _ in 0..60 {
        let t = g.target();
        let mut sc = g.scene(t);
        let mut f = Vec::new();
        for _ in 0..1 + g.n(4) {
            // Constantes : multiples de 1/4 (produits et sommes exacts).
            let mut sa: Vec<u32> = (0..16).map(|_| ((g.n(9) as f32 - 4.0) / 4.0).to_bits()).collect();
            let r = g.rect(&t);
            let mut c = g.col();
            let z = g.n(17) as f32 / 16.0;
            let fr = match g.n(10) {
                0 => {
                    // Seuil entre deux niveaux : le rouge interpolé n'y tombe pas.
                    sa[0] = ((g.n(255) as f32 + 0.5) / 255.0).to_bits();
                    g.frag(pk.clone(), 0, NOBLEND)
                }
                1 => {
                    sa[..4].copy_from_slice(&g.sa_col()[..4]);
                    sa[4] = (g.n(17) as f32 / 16.0).to_bits();
                    g.frag(pd.clone(), 0, NOBLEND)
                }
                2 => {
                    sa[0] = g.r.u32();
                    g.frag(pn.clone(), 7, NOBLEND)
                }
                _ => {
                    let p = g.p_rand();
                    g.frag(p, 9, NOBLEND)
                }
            };
            c[0] = g.n(256) as f32 / 255.0;
            let tris = g.quad(r, z, c, [0.0, 0.0, 1.0, 1.0]);
            let mut d = g.draw(&t, Some(fr), sa, tris);
            g.tests(&t, &mut d);
            f.push(d);
        }
        sc.flushes.push(f);
        if let Err(e) = g.both(&sc, &mut st) {
            return Some(Err(e));
        }
    }
    Some(Ok(st))
}

/// Le programme écrit dans l'image entre les dessins ; une image dessinée sert de texture.
fn memoire(fault: u32) -> Option<Result<Stat, String>> {
    let mut g = rig(fault)?;
    let mut st = Stat::default();
    let p = g.p_uni();
    for _ in 0..16 {
        let t = g.target();
        let mut sc = g.scene(t);
        for i in 0..3 {
            let mut f = Vec::new();
            for _ in 0..1 + g.n(3) {
                let b = if i == 1 { Blend { on: true, color: 1, alpha: 1, src: 4, dst: 5, asrc: 1, adst: 0, mask: 15 } } else { NOBLEND };
                let fr = g.frag(p.clone(), 0, b);
                let (sa, r) = (g.sa_col(), g.rect(&t));
                let tris = g.quad(r, 0.5, [0.0; 4], [0.0; 4]);
                f.push(g.draw(&t, Some(fr), sa, tris));
            }
            sc.flushes.push(f);
            if i < 2 || g.n(2) == 0 {
                for _ in 0..40 {
                    sc.pokes.push((i, g.n(t.w as u32), g.n(t.h as u32), g.r.u32()));
                }
                let (x0, y0) = (g.n(t.w as u32 - 12), g.n(t.h as u32 - 12));
                for k in 0..144 {
                    sc.pokes.push((i, x0 + k % 12, y0 + k / 12, g.r.u32()));
                }
            }
        }
        if let Err(e) = g.both(&sc, &mut st) {
            return Some(Err(e));
        }
    }
    // Image dessinée puis lue comme texture, sans passer par la mémoire.
    let pt = g.p_tex(0);
    for _ in 0..8 {
        let sw = g.n(4);
        let t2 = Target { mem: g.v.mem, color: FB2, format: sw << 20, layout: 0, stride: 64, w: 64, h: 64 };
        let t1 = g.target();
        let (i1, i2) = (g.scene(t1).init, g.scene(t2).init);
        let mut words = TexWords([0; 4]);
        words.set(1, 29, 3, T_LINEAR);
        words.set_width(64);
        words.set_height(64);
        words.set_format(0x0C00_0000 | sw << 12);
        words.set_data(FB2);
        let mut d2 = Vec::new();
        for _ in 0..3 {
            let fr = g.frag(p.clone(), 0, NOBLEND);
            let (sa, r) = (g.sa_col(), g.rect(&t2));
            let tris = g.quad(r, 0.5, [0.0; 4], [0.0; 4]);
            d2.push(g.draw(&t2, Some(fr), sa, tris));
        }
        let fr = g.frag(pt.clone(), 9, NOBLEND);
        let (x0, y0) = (g.n(24) as i32 - 8, g.n(24) as i32 - 8);
        let tris = g.quad([x0, y0, x0 + 64, y0 + 64], 0.5, [0.0; 4], [0.0, 0.0, 1.0, 1.0]);
        let mut d1 = g.draw(&t1, Some(fr), vec![0; 16], tris);
        let m = g.v.mem;
        let (n1, n2) = (i1.len() as u32, i2.len() as u32);
        let mut out = Vec::new();
        for gpu in [false, true] {
            m.slice_mut(FB, n1).copy_from_slice(&i1);
            m.slice_mut(FB2, n2).copy_from_slice(&i2);
            if gpu {
                if !g.g.flush(&t2, &d2, &DepthSpec { key: 2, load: false, z: 1.0, s: 0, first: true, drop: true }) {
                    return Some(Err("vidage refusé".into()));
                }
                g.g.end_scene(2, false);
                let id = g.g.direct(&words);
                if id.is_none() && fault == 0 {
                    return Some(Err("image non prise comme texture".into()));
                }
                d1.samplers = vec![Some(match id {
                    Some(id) => Sampler::surface(&words, id),
                    None => {
                        g.g.need(FB2, n2);
                        Sampler::new(&words, Arc::new(crate::vita::tex::decode(&m, &words)))
                    }
                })];
                if !g.g.flush(&t1, std::slice::from_ref(&d1), &DepthSpec { key: 1, load: false, z: 1.0, s: 0, first: true, drop: true }) {
                    return Some(Err("vidage refusé".into()));
                }
                g.g.end_scene(1, false);
                g.g.need_target(&t1);
                g.g.need_target(&t2);
            } else {
                let mut d = DepthBuf { w: 64, h: 64, z: vec![1.0; 4096], s: vec![0; 4096] };
                raster::flush(&t2, &mut d, &d2, 1);
                d1.samplers = vec![Some(Sampler::new(&words, Arc::new(crate::vita::tex::decode(&m, &words))))];
                let len = (t1.w * t1.h) as usize;
                let mut d = DepthBuf { w: t1.w, h: t1.h, z: vec![1.0; len], s: vec![0; len] };
                raster::flush(&t1, &mut d, std::slice::from_ref(&d1), 1);
            }
            let mut v = m.slice(FB, n1).to_vec();
            v.extend_from_slice(m.slice(FB2, n2));
            out.push(v);
        }
        st.add(&out[0], &out[1]);
    }
    Some(Ok(st))
}

/// Résolution interne doublée : rectangles sur des pixels entiers, écritures du programme.
fn echelle(fault: u32) -> Option<Result<Stat, String>> {
    let mut g = rig(fault)?;
    g.g.set_scale(2);
    let mut st = Stat::default();
    let p = g.p_uni();
    for _ in 0..16 {
        let t = g.target();
        let mut sc = g.scene(t);
        for i in 0..2 {
            let mut f = Vec::new();
            for _ in 0..1 + g.n(4) {
                let fr = g.frag(p.clone(), 0, NOBLEND);
                let (sa, r) = (g.sa_col(), g.rect(&t));
                let z = g.n(17) as f32 / 16.0;
                let tris = g.quad(r, z, [0.0; 4], [0.0; 4]);
                let mut d = g.draw(&t, Some(fr), sa, tris);
                g.tests(&t, &mut d);
                f.push(d);
            }
            sc.flushes.push(f);
            for _ in 0..30 {
                sc.pokes.push((i, g.n(t.w as u32), g.n(t.h as u32), g.r.u32()));
            }
        }
        if let Err(e) = g.both(&sc, &mut st) {
            return Some(Err(e));
        }
    }
    Some(Ok(st))
}

const FAMS: [(&str, Fam, u32); 8] = [("unis", unis, 0), ("degrades", degrades, 1), ("melange", melange, 1), ("textures_proches", textures_proches, 0), ("textures_lineaires", textures_lineaires, 2), ("programmes", programmes, 0), ("memoire", memoire, 0), ("echelle", echelle, 0)];

fn check(name: &str) {
    let &(_, f, tol) = FAMS.iter().find(|f| f.0 == name).unwrap();
    let Some(r) = f(0) else { return };
    let st = r.unwrap();
    println!("{name} : {st:?}");
    assert!(st.px > 0 && st.max <= tol, "{name} : {st:?}");
    // Bilinéaire : l'écart de 2 reste l'exception.
    assert!(tol < 2 || st.over1 * 200 <= st.px, "{name} : {st:?}");
}

#[test]
fn gpu_unis() {
    check("unis");
}
#[test]
fn gpu_degrades() {
    check("degrades");
}
#[test]
fn gpu_melange() {
    check("melange");
}
#[test]
fn gpu_textures_proches() {
    check("textures_proches");
}
#[test]
fn gpu_textures_lineaires() {
    check("textures_lineaires");
}
#[test]
fn gpu_programmes() {
    check("programmes");
}
#[test]
fn gpu_memoire() {
    check("memoire");
}
#[test]
fn gpu_echelle() {
    check("echelle");
}

/// Fautes volontaires (`Opts::fault`) : chacune doit être vue par une famille au moins.
#[test]
fn gpu_fautes() {
    if rig(0).is_none() {
        return;
    }
    const NAMES: [&str; 10] = ["découpe ignorée", "facteur de mélange changé", "test de profondeur changé", "stencil ignoré", "registres secondaires décalés", "fusion sautée au retour en mémoire", "masque de couleur ignoré", "mode d'adresse forcé", "écritures du programme non vues", "couleur interpolée remplacée"];
    for fault in 1..=10u32 {
        let mut seen = Vec::new();
        for &(name, f, tol) in &FAMS {
            match f(fault).unwrap() {
                Ok(st) if st.max <= tol => {}
                _ => seen.push(name),
            }
        }
        println!("faute {fault} ({}) : vue par {seen:?}", NAMES[fault as usize - 1]);
        assert!(!seen.is_empty(), "faute {fault} passée inaperçue");
    }
}

/// Affichage sans relecture : l'image de la vue est celle de la mémoire.
#[test]
fn gpu_affichage() {
    let Some(mut g) = rig(0) else { return };
    let view = g.g.view();
    let p = g.p_uni();
    for k in [1u32, 2] {
        g.g.set_scale(k);
        let t = Target { mem: g.v.mem, color: FB, format: 0, layout: 0, stride: 64, w: 64, h: 48 };
        let mut sc = g.scene(t);
        let mut f = Vec::new();
        for _ in 0..5 {
            let fr = g.frag(p.clone(), 0, NOBLEND);
            let (sa, r) = (g.sa_col(), g.rect(&t));
            let tris = g.quad(r, 0.5, [0.0; 4], [0.0; 4]);
            f.push(g.draw(&t, Some(fr), sa, tris));
        }
        sc.flushes.push(f);
        g.v.mem.slice_mut(FB, sc.init.len() as u32).copy_from_slice(&sc.init);
        assert!(g.g.flush(&t, &sc.flushes[0], &DepthSpec { key: 1, load: false, z: 1.0, s: 0, first: true, drop: true }));
        g.g.end_scene(1, false);
        assert!(g.g.present(FB, 64, 64, 48));
        view.capture(0);
        let (px, w, h) = view.read(0).unwrap();
        assert_eq!((w, h), (64 * k, 48 * k));
        g.g.need_target(&t);
        for y in 0..48 {
            for x in 0..64 {
                let m = g.v.mem.r32(FB + (y * 64 + x) * 4);
                for (dx, dy) in [(0, 0), (k - 1, k - 1)] {
                    let v = px[((y * k + dy) * w + x * k + dx) as usize];
                    assert_eq!(v & 0xFF_FFFF, m & 0xFF_FFFF, "échelle {k}, pixel {x}, {y}");
                }
            }
        }
    }
    // Image que seul le programme écrit : rien à montrer d'ici.
    assert!(!g.g.present(FB2, 64, 64, 48));
}

/// Programmes produits par le compilateur de la console (VITA_GXP = dossier, hors du dépôt), entrées au hasard.
/// Conversion en octets par le programme puis mélange : deux arrondis, écart de 2 au plus (rare).
#[test]
fn gpu_gxp() {
    let Ok(dir) = std::env::var("VITA_GXP") else { return };
    let Some(mut g) = rig(0) else { return };
    let mut names: Vec<String> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.ends_with("_f.gxp")).collect();
    names.sort();
    let mut all = Stat::default();
    for (k, name) in names.iter().enumerate() {
        let data = std::fs::read(format!("{dir}/{name}")).unwrap();
        let at = FILE + 0x1_0000 * k as u32;
        g.v.mem.slice_mut(at, data.len() as u32).copy_from_slice(&data);
        let gx = Arc::new(Gxp::parse(&g.v.mem, at).expect(name));
        let mut st = Stat::default();
        for _ in 0..12 {
            let t = g.target();
            let mut sc = g.scene(t);
            let mut f = Vec::new();
            for _ in 0..1 + g.n(3) {
                let b = if g.n(2) == 0 { NOBLEND } else { Blend { on: true, color: 1, alpha: 1, src: 4, dst: 5, asrc: 1, adst: 5, mask: 15 } };
                let fr = g.frag(gx.clone(), gx.out_ty, b);
                let mut sa: Vec<u32> = (0..256).map(|_| (g.n(256) as f32 / 255.0).to_bits()).collect();
                for &(r, v) in &gx.literals {
                    sa[r as usize & 255] = v;
                }
                let persp = g.n(2) == 0;
                let mut tris = g.tris(&t, 2, persp, false);
                for v in tris.iter_mut().flatten() {
                    for s in 0..VARS {
                        if s != 1 && s != 4 {
                            v.v[s] = g.col();
                        }
                    }
                }
                let mut d = g.draw(&t, Some(fr), sa, tris);
                // Bilinéaire : au plus proche, un triangle quelconque prend parfois le texel voisin à une frontière.
                let lin = true;
                d.samplers = (0..16)
                    .map(|_| {
                        let lv = vec![g.image(8, 8)];
                        Some(g.sampler(lv, lin))
                    })
                    .collect();
                f.push(d);
            }
            sc.flushes.push(f);
            g.both(&sc, &mut st).expect(name);
        }
        println!("{name} : {st:?}");
        assert!(st.max <= 2 && st.over1 * 200 <= st.px, "{name} : {st:?}");
        all.px += st.px;
    }
    assert!(all.px > 0);
}
