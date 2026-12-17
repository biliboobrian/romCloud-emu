//! Programmes de pixels USSE traduits en WGSL : troisième réalisation du moteur abstrait de `usse` (après
//! l'interpréteur et Cranelift). Une voie par pixel ; les registres sont des mots de 32 bits, comme sur la console
//! (mêmes conversions de formats, bit pour bit) ; les opérations flottantes sont celles du processeur graphique.
//!
//! Le programme de sommets reste traduit pour le processeur (sommets déjà à l'écran) : celui d'ici ne fait que
//! poser la position et passer les valeurs à interpoler.
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;
use std::mem::offset_of;

use super::super::gxp::{self, Gxp, Input};
use super::super::usse::{slot_of, Back, Bank, Ctx, Fc, Lower, Opnd, Ty, U};

/// Arrondit un flottant à onze chiffres binaires, au plus proche (pair), avant la conversion câblée en demi-précision :
/// WGSL ne fixe pas l'arrondi de celle-ci, et les pilotes suppriment un aller-retour « inutile » (donc l'arrondi avec).
const ROUND: &str = "fn rh(a: u32) -> f32 { return bitcast<f32>((a + 0xFFFu + ((a >> 13u) & 1u)) & 0xFFFFE000u); }\n";

/// Programme traduit.
pub struct Built {
    pub wgsl: String,
    /// Valeurs interpolées employées (sources de `raster::Vert::v`), dans l'ordre des emplacements 1, 2…
    pub vars: Vec<u8>,
    /// Unités de texture lues, dans l'ordre des liaisons.
    pub units: Vec<u32>,
    /// Mots des registres secondaires envoyés (multiple de 4).
    pub nsa: u32,
    /// Lit l'image en cours (mélange programmé).
    pub native: bool,
}

impl Built {
    /// Octets des réglages d'un dessin : taille, textures, registres secondaires.
    pub fn uni_size(&self) -> usize {
        16 + 16 * self.units.len().max(1) + 4 * self.nsa.max(4) as usize
    }
    pub fn vsize(&self) -> usize {
        16 + 16 * self.vars.len()
    }
}

struct Wg<'a> {
    s: String,
    n: u32,
    regs: BTreeSet<String>,
    /// Valeurs permutées entre voies (dérivées) : source et ordre.
    perm: HashMap<u32, (u32, [usize; 4])>,
    g: &'a Gxp,
    units: &'a [u32],
    bad: Option<String>,
    /// Valeur en cours des registres (programme sans saut : chaque lecture a une seule source).
    cur: HashMap<String, u32>,
    /// Mots faits de morceaux : mot d'avant, valeur, place, taille.
    parts: HashMap<u32, (u32, u32, u32, u32)>,
}

fn reg(off: usize) -> String {
    let r = |base: usize, n: usize| (off >= base && off < base + 16 * n).then(|| (off - base) / 16);
    if let Some(i) = r(offset_of!(Ctx, temp), 256) {
        format!("t{i}")
    } else if let Some(i) = r(offset_of!(Ctx, pa), 256) {
        format!("pa{i}")
    } else if let Some(i) = r(offset_of!(Ctx, out), 64) {
        format!("o{i}")
    } else if let Some(i) = r(offset_of!(Ctx, sa), 256) {
        format!("sa{i}")
    } else if let Some(i) = r(offset_of!(Ctx, int), 16) {
        format!("g{i}")
    } else if let Some(i) = r(offset_of!(Ctx, idx), 4) {
        format!("ix{i}")
    } else if let Some(i) = r(offset_of!(Ctx, pred), 4) {
        format!("p{i}")
    } else if off == offset_of!(Ctx, active) {
        "act".into()
    } else if off == offset_of!(Ctx, kill) {
        "kill".into()
    } else if off == offset_of!(Ctx, depth) {
        "dep".into()
    } else if let Some(i) = r(offset_of!(Ctx, wait), 64) {
        format!("w{i}")
    } else if let Some(i) = r(offset_of!(Ctx, tmp), 24) {
        format!("m{i}")
    } else {
        "m0".into()
    }
}

impl Wg<'_> {
    fn e(&mut self, x: String) -> u32 {
        let id = self.n;
        self.n += 1;
        let _ = writeln!(self.s, "    let v{id} = {x};");
        id
    }
    fn name(&mut self, n: &str) -> String {
        self.regs.insert(n.to_string());
        n.to_string()
    }
    /// Registre écrit autrement que par `st`.
    fn name_w(&mut self, n: &str) -> String {
        self.cur.remove(n);
        self.name(n)
    }
    fn f2(&mut self, op: &str, a: u32, b: u32) -> u32 {
        self.e(format!("bitcast<u32>(bitcast<f32>(v{a}) {op} bitcast<f32>(v{b}))"))
    }
    fn f1(&mut self, f: &str, a: u32) -> u32 {
        self.e(format!("bitcast<u32>({f}(bitcast<f32>(v{a})))"))
    }
    /// Lecture d'une texture : coordonnées (expression vec2), genre du niveau de détail ; rend le nom du vec4.
    fn sample(&mut self, unit: Option<usize>, uv: &str, mode: u32, ex: [&str; 4]) -> String {
        let id = self.n;
        self.n += 1;
        let Some(j) = unit else {
            let _ = writeln!(self.s, "    let s{id} = vec4<f32>(0.0, 0.0, 0.0, 1.0);");
            return format!("s{id}");
        };
        let _ = writeln!(self.s, "    let q{id} = select({uv}, abs({uv}), vec2<bool>(u.tx[{j}].y != 0.0, u.tx[{j}].z != 0.0));");
        let call = match mode {
            1 => format!("textureSampleBias(tex{j}, smp{j}, q{id}, clamp(u.tx[{j}].x + {}, -16.0, 15.99))", ex[0]),
            2 => format!("textureSampleLevel(tex{j}, smp{j}, q{id}, {} + u.tx[{j}].x)", ex[0]),
            3 => format!("textureSampleGrad(tex{j}, smp{j}, q{id}, vec2<f32>({}, {}), vec2<f32>({}, {}))", ex[0], ex[1], ex[2], ex[3]),
            _ => format!("textureSampleBias(tex{j}, smp{j}, q{id}, u.tx[{j}].x)"),
        };
        let _ = writeln!(self.s, "    let r{id} = {call};");
        let _ = writeln!(self.s, "    let s{id} = vec4<f32>(r{id}.xyz, select(r{id}.w, 1.0, u.tx[{j}].w != 0.0));");
        format!("s{id}")
    }
}

impl Back for Wg<'_> {
    type V = u32;
    fn k(&mut self, v: u32) -> u32 {
        self.e(format!("{v}u"))
    }
    fn ld(&mut self, off: usize) -> u32 {
        let n = self.name(&reg(off));
        if let Some(&v) = self.cur.get(&n) {
            return v;
        }
        let v = self.e(n.clone());
        self.cur.insert(n, v);
        v
    }
    fn st(&mut self, off: usize, v: u32) {
        let n = self.name(&reg(off));
        let _ = writeln!(self.s, "    {n} = v{v};");
        self.cur.insert(n, v);
    }
    fn iadd(&mut self, a: u32, b: u32) -> u32 {
        self.e(format!("v{a} + v{b}"))
    }
    fn isub(&mut self, a: u32, b: u32) -> u32 {
        self.e(format!("v{a} - v{b}"))
    }
    fn imul(&mut self, a: u32, b: u32) -> u32 {
        self.e(format!("v{a} * v{b}"))
    }
    fn and(&mut self, a: u32, b: u32) -> u32 {
        self.e(format!("v{a} & v{b}"))
    }
    fn or(&mut self, a: u32, b: u32) -> u32 {
        self.e(format!("v{a} | v{b}"))
    }
    fn xor(&mut self, a: u32, b: u32) -> u32 {
        self.e(format!("v{a} ^ v{b}"))
    }
    fn shi(&mut self, k: u8, a: u32, n: u32) -> u32 {
        match (k, n) {
            (_, 0) => a,
            (2, n) => self.e(format!("bitcast<u32>(bitcast<i32>(v{a}) >> {}u)", n.min(31))),
            (_, n) if n >= 32 => self.e("0u".into()),
            (0, n) => self.e(format!("v{a} << {n}u")),
            (_, n) => self.e(format!("v{a} >> {n}u")),
        }
    }
    fn shv(&mut self, k: u8, a: u32, n: u32) -> u32 {
        match k {
            0 => self.e(format!("v{a} << (v{n} & 31u)")),
            1 => self.e(format!("v{a} >> (v{n} & 31u)")),
            _ => self.e(format!("bitcast<u32>(bitcast<i32>(v{a}) >> (v{n} & 31u))")),
        }
    }
    fn fadd(&mut self, a: u32, b: u32) -> u32 {
        self.f2("+", a, b)
    }
    fn fsub(&mut self, a: u32, b: u32) -> u32 {
        // Différence entre voies voisines du groupe de 2 × 2 pixels : dérivée à l'écran.
        if let (Some(&(x, p)), Some(&(y, q))) = (self.perm.get(&a), self.perm.get(&b)) {
            if x == y {
                let d = match (p, q) {
                    ([1, 1, 3, 3], [0, 0, 2, 2]) => Some("dpdxFine"),
                    ([2, 3, 2, 3], [0, 1, 0, 1]) => Some("dpdyFine"),
                    _ => None,
                };
                if let Some(d) = d {
                    return self.e(format!("bitcast<u32>({d}(bitcast<f32>(v{x})) * u.size.z)"));
                }
            }
        }
        self.f2("-", a, b)
    }
    fn fmul(&mut self, a: u32, b: u32) -> u32 {
        self.f2("*", a, b)
    }
    fn fdiv(&mut self, a: u32, b: u32) -> u32 {
        self.f2("/", a, b)
    }
    fn fsqrt(&mut self, a: u32) -> u32 {
        self.f1("sqrt", a)
    }
    fn floor(&mut self, a: u32) -> u32 {
        self.f1("floor", a)
    }
    fn nearest(&mut self, a: u32) -> u32 {
        self.f1("round", a)
    }
    fn fcmp(&mut self, c: Fc, a: u32, b: u32) -> u32 {
        let (x, y) = (format!("bitcast<f32>(v{a})"), format!("bitcast<f32>(v{b})"));
        let t = match c {
            Fc::Eq => format!("{x} == {y}"),
            Fc::Ne => format!("{x} != {y}"),
            Fc::Lt => format!("{x} < {y}"),
            Fc::Le => format!("{x} <= {y}"),
            Fc::Uno => format!("({x} != {x}) || ({y} != {y})"),
        };
        self.e(format!("select(0u, 0xFFFFFFFFu, {t})"))
    }
    fn icmp(&mut self, c: u8, a: u32, b: u32) -> u32 {
        let t = match c {
            0 => format!("v{a} == v{b}"),
            1 => format!("bitcast<i32>(v{a}) < bitcast<i32>(v{b})"),
            _ => format!("v{a} < v{b}"),
        };
        self.e(format!("select(0u, 0xFFFFFFFFu, {t})"))
    }
    fn sel(&mut self, m: u32, a: u32, b: u32) -> u32 {
        self.e(format!("(v{a} & v{m}) | (v{b} & ~v{m})"))
    }
    fn f2i(&mut self, a: u32) -> u32 {
        self.e(format!("bitcast<u32>(i32(bitcast<f32>(v{a})))"))
    }
    fn i2f(&mut self, a: u32) -> u32 {
        self.e(format!("bitcast<u32>(f32(bitcast<i32>(v{a})))"))
    }
    fn u2f(&mut self, a: u32) -> u32 {
        self.e(format!("bitcast<u32>(f32(v{a}))"))
    }
    fn perm(&mut self, a: u32, p: [usize; 4]) -> u32 {
        let id = self.e(format!("v{a}"));
        self.perm.insert(id, (a, p));
        id
    }
    fn call(&mut self, kind: u32, arg: u32, arg2: u32) {
        match kind {
            0 => {
                let unit = self.g.samplers.iter().find(|s| s.0 == arg).map(|s| s.1);
                let j = unit.and_then(|u| self.units.iter().position(|&x| x == u));
                if unit.is_some_and(|u| self.g.cube(u)) || arg2 >> 4 & 15 > 2 {
                    self.bad = Some("texture en cube".into());
                }
                let m: Vec<String> = (0..7).map(|i| format!("bitcast<f32>({})", self.name(&format!("m{i}")))).collect();
                let uv = format!("vec2<f32>({}, {})", m[0], m[1]);
                let s = self.sample(j, &uv, arg2 & 15, [m[3].as_str(), m[4].as_str(), m[5].as_str(), m[6].as_str()]);
                for (i, c) in ["x", "y", "z", "w"].iter().enumerate() {
                    let n = self.name_w(&format!("m{}", 16 + i));
                    let _ = writeln!(self.s, "    {n} = bitcast<u32>({s}.{c});");
                }
            }
            3 | 4 => {
                let (a, r) = (self.name("m0"), self.name_w("m16"));
                let _ = writeln!(self.s, "    {r} = bitcast<u32>({}(bitcast<f32>({a})));", if kind == 3 { "log2" } else { "exp2" });
            }
            1 | 2 => self.bad = Some("accès à la mémoire".into()),
            _ => self.bad = Some("registre calculé".into()),
        }
    }
    fn half(&mut self, to: bool, a: u32) -> Option<u32> {
        Some(if to { self.e(format!("pack2x16float(vec2<f32>(rh(v{a}), 0.0))")) } else { self.e(format!("bitcast<u32>(unpack2x16float(v{a}).x)")) })
    }
    fn join(&mut self, old: u32, v: u32, sh: u32, n: u32) -> Option<u32> {
        let r = self.e(format!("insertBits(v{old}, v{v}, {sh}u, {n}u)"));
        self.parts.insert(r, (old, v, sh, n));
        Some(r)
    }
    fn part(&mut self, mut w: u32, sh: u32, n: u32) -> Option<u32> {
        while let Some(&(old, v, s, m)) = self.parts.get(&w) {
            if (s, m) == (sh, n) {
                return Some(self.e(format!("v{v} & {}u", (1u32 << n) - 1)));
            }
            if s < sh + n && sh < s + m {
                break;
            }
            w = old;
        }
        Some(self.e(format!("extractBits(v{w}, {sh}u, {n}u)")))
    }
}

/// Programme sans couleur (programme de pixels désactivé) : profondeur et gabarit seuls.
pub fn depth_only() -> Built {
    let wgsl = "struct U { size: vec4<f32>, tx: array<vec4<f32>, 1>, sa: array<vec4<u32>, 1> }
@group(0) @binding(0) var<uniform> u: U;
@vertex fn vs(@location(0) pos: vec4<f32>) -> @builtin(position) vec4<f32> {
    let w = 1.0 / pos.w;
    return vec4<f32>((pos.x * u.size.x - 1.0) * w, (1.0 - pos.y * u.size.y) * w, pos.z * w, w);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"
    .to_string();
    Built { wgsl, vars: Vec::new(), units: Vec::new(), nsa: 4, native: false }
}

/// Traduit le programme de pixels `g` ; `ty` : type de sa sortie (voir `raster::output`). Err : repli logiciel.
pub fn build(g: &Gxp, ty: u32) -> Result<Built, String> {
    let p = &g.primary;
    if let Some(w) = p.unknown.first() {
        return Err(format!("instruction {w:016x} inconnue"));
    }
    if p.ops.iter().enumerate().any(|(i, o)| matches!(o.u, U::Branch(t) if t <= i)) {
        return Err("boucle".into());
    }
    let native = g.flags & gxp::NATIVE != 0;
    let mut vars: Vec<u8> = Vec::new();
    let mut units: Vec<u32> = g.samplers.iter().map(|s| s.1).collect();
    for i in &g.inputs {
        match *i {
            Input::Var { src, .. } if src != 0 => vars.push(src),
            Input::Tex { coord, unit, .. } => {
                vars.push(coord);
                units.push(unit);
            }
            _ => {}
        }
    }
    vars.sort_unstable();
    vars.dedup();
    units.sort_unstable();
    units.dedup();
    if vars.iter().any(|&v| v as usize >= super::super::raster::VARS) || units.iter().any(|&u| u >= 16) {
        return Err("entrée hors des bornes".into());
    }
    if units.iter().any(|&u| g.cube(u)) {
        return Err("texture en cube".into());
    }
    let loc = |src: u8| vars.iter().position(|&v| v == src).unwrap();
    let nop = Opnd { bank: Bank::Pa, num: 0, ty: Ty::F32, swz: [0, 1, 2, 3], neg: false, abs: false };
    let mut w = Wg { s: String::new(), n: 0, regs: BTreeSet::new(), perm: HashMap::new(), g, units: &units, bad: None, cur: HashMap::new(), parts: HashMap::new() };
    // Entrées : valeurs interpolées et textures lues d'avance, rangées dans les registres comme `raster::put_inputs`.
    for i in &g.inputs {
        match *i {
            Input::Var { src, comps, ty, pa } => {
                for c in 0..comps.min(4) as u32 {
                    let x = if src == 0 {
                        ["a.pos.x / u.size.z", "a.pos.y / u.size.z", "a.pos.z", "1.0 / a.pos.w"][c as usize].to_string()
                    } else {
                        format!("a.v{}[{c}]", loc(src))
                    };
                    let v = w.e(format!("bitcast<u32>({x})"));
                    let mut l = Lower { b: &mut w, masked: false, branches: false };
                    let v = if ty == Ty::U8 { l.to_u8(v) } else { v };
                    l.put(&Opnd { num: pa, ty, ..nop }, c, v, None);
                }
            }
            Input::Tex { coord, proj, unit, fmt, pa } => {
                let k = loc(coord);
                let uv = if proj != 0 { format!("(a.v{k}.xy / a.v{k}[{proj}])") } else { format!("a.v{k}.xy") };
                let j = units.iter().position(|&x| x == unit);
                let s = w.sample(j, &uv, 0, [""; 4]);
                let ty = match fmt {
                    3 => Ty::F32,
                    2 => Ty::F16,
                    _ => Ty::U8,
                };
                for (c, n) in ["x", "y", "z", "w"].iter().enumerate() {
                    let v = w.e(format!("bitcast<u32>({s}.{n})"));
                    let mut l = Lower { b: &mut w, masked: false, branches: false };
                    let v = if ty == Ty::U8 { l.to_u8(v) } else { v };
                    l.put(&Opnd { num: pa, ty, ..nop }, c as u32, v, None);
                }
            }
        }
    }
    if native {
        // Mélange programmé : la couleur de l'image arrive dans les registres de sortie.
        let _ = writeln!(w.s, "    let fb = textureLoad(fbt, vec2<i32>(a.pos.xy), 0);");
        for (c, n) in ["x", "y", "z", "w"].iter().enumerate() {
            let v = w.e(format!("bitcast<u32>(fb.{n})"));
            let mut l = Lower { b: &mut w, masked: false, branches: false };
            let (v, t) = if ty == 1 { (v, Ty::F16) } else { (l.to_u8(v), Ty::U8) };
            l.put(&Opnd { bank: Bank::Out, num: 0, ty: t, ..nop }, c as u32, v, None);
        }
    }
    let slots = slot_of(p);
    let branches = !p.labels.is_empty();
    for pc in 0..=p.ops.len() {
        if let Some(&s) = slots.get(&pc) {
            let (a, x) = (w.name_w("act"), w.name_w(&format!("w{s}")));
            let _ = writeln!(w.s, "    {a} = {a} | {x};\n    {x} = 0u;");
        }
        let Some(o) = p.ops.get(pc) else { break };
        if let U::Branch(t) = o.u {
            let m = Lower { b: &mut w, masked: p.masked, branches }.masks(o.pred)[0].unwrap();
            let (a, x) = (w.name_w("act"), w.name_w(&format!("w{}", slots[&t])));
            let _ = writeln!(w.s, "    {x} = {x} | v{m};\n    {a} = {a} & ~v{m};");
        } else {
            Lower { b: &mut w, masked: p.masked, branches }.op(o);
        }
    }
    // Sortie : registres de sortie (mélange programmé) ou premiers registres d'entrée.
    let bank = if native { Bank::Out } else { Bank::Pa };
    let mut col = Vec::new();
    for c in 0..4u32 {
        let t = match ty {
            0 => Ty::F32,
            1 => Ty::F16,
            2 => Ty::C10,
            5 => Ty::U16,
            6 => Ty::S16,
            8 => Ty::S8,
            _ => Ty::U8,
        };
        let v = Lower { b: &mut w, masked: false, branches: false }.raw(&Opnd { bank, num: 0, ty: t, ..nop }, c);
        col.push(match t {
            Ty::F32 | Ty::F16 | Ty::C10 => format!("bitcast<f32>(v{v})"),
            Ty::U16 => format!("f32(v{v}) / 65535.0"),
            Ty::S16 => format!("max(f32(bitcast<i32>(v{v})) / 32767.0, -1.0)"),
            Ty::S8 => format!("max(f32(bitcast<i32>(v{v})) / 127.0, -1.0)"),
            _ => format!("f32(v{v}) / 255.0"),
        });
    }
    if let Some(b) = w.bad {
        return Err(b);
    }
    let depth = g.flags & gxp::DEPTH != 0;
    if depth {
        w.name("dep");
    }
    if p.kills {
        w.name("kill");
    }
    let mut nsa = 0;
    let mut decl = String::new();
    for r in &w.regs {
        let init = if let Some(i) = r.strip_prefix("sa").and_then(|i| i.parse::<u32>().ok()) {
            nsa = nsa.max(i + 1);
            format!("u.sa[{}][{}]", i / 4, i % 4)
        } else {
            match r.as_str() {
                "act" => "0xFFFFFFFFu".to_string(),
                "dep" => "bitcast<u32>(a.pos.z)".to_string(),
                _ => "0u".to_string(),
            }
        };
        let _ = writeln!(decl, "    var {r}: u32 = {init};");
    }
    let nsa = nsa.next_multiple_of(4).max(4);
    let mut s = String::new();
    let _ = writeln!(s, "struct U {{ size: vec4<f32>, tx: array<vec4<f32>, {}>, sa: array<vec4<u32>, {}> }}", units.len().max(1), nsa / 4);
    s.push_str("@group(0) @binding(0) var<uniform> u: U;\n");
    s.push_str(ROUND);
    for j in 0..units.len() {
        let _ = writeln!(s, "@group(1) @binding({}) var tex{j}: texture_2d<f32>;\n@group(1) @binding({}) var smp{j}: sampler;", 2 * j, 2 * j + 1);
    }
    if native {
        let _ = writeln!(s, "@group(1) @binding({}) var fbt: texture_2d<f32>;", 2 * units.len());
    }
    s.push_str("struct VIn { @location(0) pos: vec4<f32>,");
    for i in 0..vars.len() {
        let _ = write!(s, " @location({}) v{i}: vec4<f32>,", i + 1);
    }
    s.push_str(" }\nstruct VOut { @builtin(position) pos: vec4<f32>,");
    for i in 0..vars.len() {
        let _ = write!(s, " @location({i}) v{i}: vec4<f32>,");
    }
    s.push_str(" }\n@vertex fn vs(a: VIn) -> VOut {\n    var o: VOut;\n    let w = 1.0 / a.pos.w;\n    o.pos = vec4<f32>((a.pos.x * u.size.x - 1.0) * w, (1.0 - a.pos.y * u.size.y) * w, a.pos.z * w, w);\n");
    for i in 0..vars.len() {
        let _ = writeln!(s, "    o.v{i} = a.v{i};");
    }
    s.push_str("    return o;\n}\n");
    let _ = writeln!(s, "struct FOut {{ @location(0) c: vec4<f32>,{} }}", if depth { " @builtin(frag_depth) z: f32," } else { "" });
    s.push_str("@fragment fn fs(a: VOut) -> FOut {\n");
    s.push_str(&decl);
    s.push_str(&w.s);
    s.push_str("    var r: FOut;\n");
    let _ = writeln!(s, "    r.c = vec4<f32>({}, {}, {}, {});", col[0], col[1], col[2], col[3]);
    if depth {
        s.push_str("    r.z = clamp(bitcast<f32>(dep), 0.0, 1.0);\n");
    }
    if p.kills {
        s.push_str("    if kill != 0u { discard; }\n");
    }
    s.push_str("    return r;\n}\n");
    Ok(Built { wgsl: s, vars, units, nsa, native })
}
