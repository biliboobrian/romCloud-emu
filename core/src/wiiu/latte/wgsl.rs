//! Nuanceurs de pixels Latte traduits en WGSL (dessin par le processeur graphique). Mêmes règles que `interp`, pour
//! un seul fil : les masques deviennent des booléens, les registres gardent leurs 32 bits (`vec4<u32>`), les
//! textures sont lues texel par texel (`textureLoad`) et filtrées ici comme le fait `tex` (poids sur 8 bits).
use std::fmt::Write;

use super::interp::{is_dot, is_float, is_kill, is_pred};
use super::isa::*;

/// Place des données d'un dessin dans le bloc d'uniformes, en éléments de quatre mots.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layout {
    /// Paires (ressource, échantillonneur) employées : six éléments chacune à partir de `SLOTS`.
    pub slots: Vec<(u32, u32)>,
    /// Ressources distinctes : liaison de la texture.
    pub texs: Vec<u32>,
    pub cfile_at: u32,
    pub cfile: u32,
    /// Par banque : (place, nombre).
    pub blocks: [(u32, u32); 16],
    pub total: u32,
}
/// En-tête : 0 (référence alpha, fonction, échelle, -), 1 (z min, z max, -, -), 2 à 9 constantes de boucle.
pub const SLOTS: u32 = 10;
pub const SLOT: u32 = 6;
/// Taille maximale du bloc (éléments) : 64 Kio.
pub const MAX_UNI: u32 = 4096;

/// Entrée du nuanceur (registre i) : bits 0-1 valeur par défaut ; 4 paramètre ; 5 plat ; 6 sans perspective.
pub const IN_PARAM: u8 = 16;
pub const IN_FLAT: u8 = 32;
pub const IN_LINEAR: u8 = 64;

/// Emploi d'un nuanceur par un dessin : ce qui change le programme sans changer le microcode.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Link {
    pub inputs: Vec<u8>,
    pub pos_gpr: Option<u8>,
    pub face: Option<(u8, u8)>,
    /// Par cible : sortie du nuanceur, et genre (0 flottant, 1 arrondi sur 8 bits ici).
    pub outs: Vec<(u8, u8)>,
    pub alpha: bool,
    /// Profondeur : 0 celle du triangle, 1 bornée ici (variable à part), 2 écrite par le nuanceur.
    pub zmode: u8,
    /// Réglages figés dans le programme (voir `frozen`) : test alpha, puis un par place de texture. Vide : tout est lu
    /// dans les constantes du dessin.
    pub spec: Vec<u64>,
}

/// Genre d'une place de texture, figé dans un programme : tout ce qui n'est pas une taille, un niveau ou une couleur.
/// `w` : les données de la place (None : pas de texture).
pub fn frozen(w: Option<&[u32; 24]>) -> u64 {
    let Some(w) = w else { return 1 << 62 };
    // Filtre des tranches : sans effet ici ; des niveaux : sans objet s'il n'y en a qu'un.
    let cf = w[7] & !(16 | if w[3] == 1 { 12 } else { 0 });
    let sel = (0..4).fold(0, |a, i| a | (w[16 + i] as u64 & 7) << (3 * i));
    1 << 63 | cf as u64 | (w[4] as u64 & 7) << 24 | (w[5] as u64 & 7) << 27 | sel << 30
}
/// Dans le mot de réglages (`flags`) : un seul niveau, une seule tranche.
pub const ONE_LEVEL: u32 = 1 << 20;
pub const ONE_SLICE: u32 = 1 << 21;
impl Link {
    /// Entrées interpolées, dans l'ordre : (registre, drapeaux).
    pub fn varyings(&self) -> Vec<(usize, u8)> {
        self.inputs.iter().enumerate().filter(|(_, f)| **f & IN_PARAM != 0).map(|(i, f)| (i, *f)).collect()
    }
    /// Mots de 32 bits par sommet : position, z à part, entrées.
    pub fn vertex_words(&self) -> usize {
        4 + 4 * (self.varyings().len() + (self.zmode == 1) as usize)
    }
}

pub fn layout(p: &Program) -> Result<Layout, String> {
    let mut l = Layout::default();
    let mut cmax = 0;
    for c in &p.cf {
        match c {
            Cf::Fetch(v) => {
                for f in v {
                    match f {
                        Fetch::Tex(t) => {
                            if matches!(t.op, 7 | 8 | 0x0B | 0x0C) {
                                continue;
                            }
                            if !l.slots.contains(&(t.resource, t.sampler)) {
                                l.slots.push((t.resource, t.sampler));
                            }
                            if !l.texs.contains(&t.resource) {
                                l.texs.push(t.resource);
                            }
                        }
                        Fetch::Vtx(_) => return Err("lecture de sommets dans un nuanceur de pixels".into()),
                    }
                }
            }
            Cf::Alu { groups, .. } => {
                for o in groups.iter().flat_map(|g| &g.ops) {
                    for s in &o.src {
                        if (256..512).contains(&s.sel) {
                            cmax = if s.rel { 256 } else { cmax.max(s.sel - 255) };
                        }
                    }
                }
            }
            Cf::Emit { .. } => return Err("émission de sommets".into()),
            _ => {}
        }
    }
    if l.texs.len() > 16 {
        return Err("plus de seize textures".into());
    }
    let mut at = SLOTS + SLOT * l.slots.len() as u32;
    l.cfile_at = at;
    l.cfile = cmax;
    at += cmax;
    for k in 0..16 {
        let n = if p.rel_blocks >> k & 1 != 0 { 4096 } else { p.blocks[k] };
        l.blocks[k] = (at, n);
        at += n;
    }
    l.total = at.max(1);
    if l.total > MAX_UNI {
        return Err("constantes trop nombreuses".into());
    }
    Ok(l)
}

const LIB: &str = r#"
fn F(x: u32) -> f32 { return bitcast<f32>(x); }
fn B(x: f32) -> u32 { return bitcast<u32>(x); }
fn S(x: u32) -> i32 { return bitcast<i32>(x); }
fn mul0(x: f32, y: f32) -> f32 { return select(x * y, 0.0, x == 0.0 || y == 0.0); }
fn sat(f: f32) -> f32 { let g = select(0.0, f, f >= 0.0); return select(1.0, g, g < 1.0); }
fn noinf(v: f32) -> f32 { return select(select(v, -3.40282347e38, v < -3.40282347e38), 3.40282347e38, v > 3.40282347e38); }
fn zinf(v: f32) -> f32 { return select(v, select(0.0, -0.0, v < 0.0), abs(v) > 3.40282347e38); }
fn mova(x: f32, fl: bool) -> u32 {
    var f = select(floor(x + 0.5), floor(x), fl);
    f = select(-256.0, f, f >= -256.0);
    f = select(f, -256.0, f > 255.0);
    return bitcast<u32>(i32(f));
}
fn mulhu(a: u32, b: u32) -> u32 {
    let al = a & 0xFFFFu; let ah = a >> 16u; let bl = b & 0xFFFFu; let bh = b >> 16u;
    let t = ah * bl + ((al * bl) >> 16u);
    let w = al * bh + (t & 0xFFFFu);
    return ah * bh + (t >> 16u) + (w >> 16u);
}
fn mulhs(a: u32, b: u32) -> u32 {
    var r = mulhu(a, b);
    if ((a >> 31u) != 0u) { r = r - b; }
    if ((b >> 31u) != 0u) { r = r - a; }
    return r;
}
fn recu(a: u32) -> u32 {
    if (a == 0u) { return 0xFFFFFFFFu; }
    if (a == 1u) { return 0u; }
    return 0xFFFFFFFFu / a + select(0u, 1u, 0xFFFFFFFFu % a == a - 1u);
}
fn reci(a: u32) -> u32 {
    if (a == 0u) { return 0u; }
    if ((a >> 31u) == 0u) { return recu(a); }
    return 0u - recu(0u - a);
}
fn cubef(x: f32, y: f32, z: f32) -> vec4f {
    let ax = abs(x); let ay = abs(y); let az = abs(z);
    if (az >= ax && az >= ay) { return vec4f(-y, select(x, -x, z < 0.0), 2.0 * z, select(4.0, 5.0, z < 0.0)); }
    if (ay >= ax) { return vec4f(select(z, -z, y < 0.0), x, 2.0 * y, select(2.0, 3.0, y < 0.0)); }
    return vec4f(-y, select(-z, z, x < 0.0), 2.0 * x, select(0.0, 1.0, x < 0.0));
}
fn cmpf(f: u32, a: f32, b: f32) -> bool {
    var r = true;
    switch f {
        case 0u { r = false; }
        case 1u { r = a < b; }
        case 2u { r = a == b; }
        case 3u { r = a <= b; }
        case 4u { r = a > b; }
        case 5u { r = a != b; }
        case 6u { r = a >= b; }
        default { }
    }
    return r;
}
// n × k (échelle, 1 à 7) sans multiplication entière, et reste positif de i par n en flottants (exact sous
// 2^24) : le compilateur d'Adreno échoue sur les multiplications de 32 bits dans les grands programmes.
fn mulk(n: i32, k: i32) -> i32 {
    return select(0, n, (k & 1) != 0) + select(0, n << 1u, (k & 2) != 0) + select(0, n << 2u, (k & 4) != 0);
}
fn modp(i: i32, n: i32) -> i32 {
    if (i >= 0 && i < n) { return i; }
    var m = i - i32(floor(f32(i) / f32(n)) * f32(n));
    if (m < 0) { m += n; }
    if (m >= n) { m -= n; }
    return m;
}
fn wrapc(i: i32, n: i32, mode: u32) -> i32 {
    var j = i;
    switch mode {
        case 0u { j = modp(i, n); }
        case 1u { let m = modp(i, n << 1u); j = select((n << 1u) - 1 - m, m, m < n); }
        case 2u, 4u { j = clamp(i, 0, n - 1); }
        case 3u, 5u { j = clamp(select(i, -1 - i, i < 0), 0, n - 1); }
        case 6u { j = select(-1, i, i >= 0 && i < n); }
        default { let q = select(i, -1 - i, i < 0); j = select(-1, q, q < n); }
    }
    return j;
}
// Réglages d'une place de texture (`cf` drapeaux, `cl` débordements, `e` composantes) : figés dans le programme, ou lus
// dans les constantes. Une place à un seul niveau ou une seule tranche le dit dans `cf`.
fn levels(s: u32, cf: u32) -> u32 { return select(U.v[s].w, 1u, (cf & 0x100000u) != 0u); }
fn slices(s: u32, cf: u32) -> u32 { return select(U.v[s].z, 1u, (cf & 0x200000u) != 0u); }
fn tfetch(t: texture_2d_array<f32>, s: u32, cf: u32, cl: vec2u, lvl: u32, x: i32, y: i32, z: i32) -> vec4f {
    let d = U.v[s]; let dz = slices(s, cf);
    let k = i32((cf >> 16u) & 15u);
    let xx = wrapc(x, mulk(i32(max(d.x >> lvl, 1u)), k), cl.x);
    let yy = wrapc(y, mulk(i32(max(d.y >> lvl, 1u)), k), cl.y);
    if ((cl.x >= 6u && xx < 0) || (cl.y >= 6u && yy < 0) || z < 0 || z >= i32(dz)) { return bitcast<vec4f>(U.v[s + 3u]); }
    return textureLoad(t, vec2i(xx, yy), z, i32(lvl));
}
fn ttest(v: vec4f, c: u32, cmp: bool, r: f32) -> vec4f {
    if (!cmp) { return v; }
    return vec4f(select(0.0, 1.0, cmpf((c >> 12u) & 7u, r, v.x)));
}
fn tplane(t: texture_2d_array<f32>, s: u32, c: u32, cl: vec2u, lvl: u32, u: f32, v: f32, z: i32, lin: bool, cmp: bool, r: f32) -> vec4f {
    // Une seule lecture écrite, en boucle : dépliée, elle fait exploser la compilation des pilotes mobiles.
    let h = select(0.0, 0.5, lin);
    let uu = u - h; let vv = v - h;
    let x = floor(uu); let y = floor(vv);
    let xi = i32(x); let yi = i32(y);
    let dim = (c >> 8u) & 7u;
    let one = dim == 0u || dim == 4u;
    let n = select(1, select(4, 2, one), lin);
    var q = array<vec4f, 4>();
    for (var i = 0; i < n; i++) { q[i] = ttest(tfetch(t, s, c, cl, lvl, xi + (i & 1), yi + (i >> 1u), z), c, cmp, r); }
    if (!lin) { return q[0]; }
    let fx = floor((uu - x) * 256.0) / 256.0; let fy = floor((vv - y) * 256.0) / 256.0;
    let a = q[0] + (q[1] - q[0]) * fx;
    if (one) { return a; }
    let b = q[2] + (q[3] - q[2]) * fx;
    return a + (b - a) * fy;
}
fn tlevel(t: texture_2d_array<f32>, s: u32, cf: u32, cl: vec2u, level: u32, c: vec3f, raw: u32, off: vec3f, lin: bool, cmp: bool, r: f32) -> vec4f {
    let d = U.v[s]; let sl = U.v[s + 5u]; let dz = slices(s, cf);
    let lvl = min(level, levels(s, cf) - 1u);
    let k = f32((cf >> 16u) & 15u);
    let lw = f32(max(d.x >> lvl, 1u)); let lh = f32(max(d.y >> lvl, 1u));
    let u = (select(c.x * lw, c.x, (raw & 1u) != 0u) + off.x) * k;
    let v = (select(c.y * lh, c.y, (raw & 2u) != 0u) + off.y) * k;
    var uu = u; var vv = v; var z = i32(min(sl.z, dz - 1u));
    switch ((cf >> 8u) & 7u) {
        case 3u { uu = (c.x - 1.0) * lw * k; vv = (c.y - 1.0) * lh * k; z = i32(clamp(floor(c.z + 0.5), 0.0, 5.0)); }
        case 4u { vv = 0.5 * k; z = i32(min(min(u32(max(floor(c.y + 0.5), 0.0)) + sl.z, sl.w), dz - 1u)); }
        case 5u, 7u { z = i32(min(min(u32(max(floor(c.z + 0.5), 0.0)) + sl.z, sl.w), dz - 1u)); }
        case 0u { vv = 0.5 * k; z = 0; }
        default { }
    }
    return tplane(t, s, cf, cl, lvl, uu, vv, z, lin, cmp, r);
}
fn tpick(c: vec4f, k: u32) -> f32 {
    if (k < 4u) { return c[k]; }
    return select(0.0, 1.0, k == 5u);
}
fn tsel(c: vec4f, e: vec4u) -> vec4f {
    return vec4f(tpick(c, e.x), tpick(c, e.y), tpick(c, e.z), tpick(c, e.w));
}
fn tsample(t: texture_2d_array<f32>, s: u32, cf: u32, cl: vec2u, e: vec4u, c: vec3f, raw: u32, off: vec3f, lod0: f32, cmp: bool, r: f32) -> vec4f {
    let lo = bitcast<vec4f>(U.v[s + 2u]); let sl = U.v[s + 5u];
    let lod = clamp(lod0, lo.x, max(lo.y, lo.x));
    let nl = f32(levels(s, cf) - 1u);
    let last = min(f32(sl.y), nl); let first = min(f32(sl.x), nl);
    let lin = select((cf & 1u) != 0u, (cf & 2u) != 0u, lod > 0.0);
    let l = clamp(lod + first, first, max(last, first));
    let mip = (cf >> 2u) & 3u;
    var a = first; var f = 0.0;
    if (mip == 1u) {
        a = min(floor(l + 0.5), max(last, first));
    } else if (mip > 1u) {
        a = floor(l);
        f = floor((l - a) * 256.0) / 256.0;
    }
    let n = select(1u, 2u, f != 0.0 && a < last);
    var o = vec4f(0.0);
    for (var i = 0u; i < n; i++) {
        let y = tlevel(t, s, cf, cl, u32(a) + i, c, raw, off, lin, cmp, r);
        if (i == 0u) { o = y; } else { o = o + (y - o) * f; }
    }
    return tsel(o, e);
}
fn tlod(s: u32, cf: u32, dx: vec3f, dy: vec3f, raw: u32) -> f32 {
    let d = U.v[s]; let dim = (cf >> 8u) & 7u;
    var n = vec3f(f32(d.x), f32(d.y), 0.0);
    if (dim == 0u || dim == 4u) { n.y = 0.0; }
    let sc = vec3f(select(n.x, 1.0, (raw & 1u) != 0u && n.x != 0.0), select(n.y, 1.0, (raw & 2u) != 0u && n.y != 0.0), 0.0);
    let a = dx * sc; let b = dy * sc;
    let m = max(dot(a, a), dot(b, b));
    if (m > 0.0 && m < 3.0e38) { return 0.5 * log2(m); }
    return -16.0;
}
// LOD d'un échantillon ordinaire : nulle si elle ne change rien.
fn tauto(s: u32, cf: u32, dx: vec3f, dy: vec3f, raw: u32) -> f32 {
    if ((((cf >> 2u) & 3u) == 0u || levels(s, cf) == 1u) && ((cf & 1u) != 0u) == ((cf & 2u) != 0u)) { return 0.0; }
    return tlod(s, cf, dx, dy, raw);
}
fn tld(t: texture_2d_array<f32>, s: u32, cf: u32, e: vec4u, c: vec4i) -> vec4f {
    let d = U.v[s]; let sl = U.v[s + 5u]; let dz = slices(s, cf);
    let k = i32((cf >> 16u) & 15u);
    let dim = (cf >> 8u) & 7u;
    let lvl = u32(max(c.w, 0)) + sl.x;
    if (lvl >= levels(s, cf)) { return tsel(vec4f(0.0), e); }
    var z = i32(min(sl.z, dz - 1u));
    if (dim == 4u) { z = c.y + i32(sl.z); }
    if (dim == 5u || dim == 7u) { z = c.z + i32(sl.z); }
    let y = select(c.y, 0, dim == 0u || dim == 4u);
    if (c.x < 0 || y < 0 || z < 0 || c.x >= i32(max(d.x >> lvl, 1u)) || y >= i32(max(d.y >> lvl, 1u)) || z >= i32(dz)) { return tsel(vec4f(0.0), e); }
    return tsel(textureLoad(t, vec2i(mulk(c.x, k) + (k >> 1u), mulk(y, k) + (k >> 1u)), z, i32(lvl)), e);
}
fn tinfo(s: u32, l: u32) -> vec4u {
    let d = U.v[s];
    let lvl = min(l, d.w - 1u);
    return vec4u(max(d.x >> lvl, 1u), max(d.y >> lvl, 1u), d.z, d.w);
}
fn tfetch4(t: texture_2d_array<f32>, s: u32, cf: u32, cl: vec2u, e: vec4u, c: vec3f, raw: u32, off: vec3f) -> vec4f {
    let d = U.v[s];
    let k = f32((cf >> 16u) & 15u);
    let u = (select(c.x * f32(d.x), c.x, (raw & 1u) != 0u) + off.x) * k - 0.5;
    let v = (select(c.y * f32(d.y), c.y, (raw & 2u) != 0u) + off.y) * k - 0.5;
    let x = i32(floor(u)); let y = i32(floor(v));
    let z = select(0, i32(c.z + 0.5), ((cf >> 8u) & 7u) == 5u);
    return vec4f(tsel(tfetch(t, s, cf, cl, 0u, x, y + 1, z), e).x, tsel(tfetch(t, s, cf, cl, 0u, x + 1, y + 1, z), e).x, tsel(tfetch(t, s, cf, cl, 0u, x + 1, y, z), e).x, tsel(tfetch(t, s, cf, cl, 0u, x, y, z), e).x);
}
"#;

const CH: [&str; 4] = ["x", "y", "z", "w"];

struct Tr<'a> {
    p: &'a Program,
    l: &'a Layout,
    spec: &'a [u64],
    o: String,
    /// Le masque vaut vrai à coup sûr (début du programme, hors de toute branche).
    all: bool,
    depth: u32,
    id: u32,
    ops: u32,
    err: Option<String>,
    regs: u32,
    /// Début de la clause en cours dans le texte (déclarations qui doivent lui survivre).
    exec_at: usize,
    /// Pile des masques : profondeur à cet endroit, et la plus grande.
    sp: u32,
    sp_max: u32,
}

/// Cases `nom[12]` d'un tableau lu seulement à des places fixes : une variable chacune (les pilotes mobiles gardent
/// les tableaux en mémoire). Renvoie leurs déclarations.
fn split(text: &mut String, name: &str, n: u32) -> String {
    let open = format!("{name}[");
    let fixed = |t: &str| t.find(']').and_then(|e| t[..e].parse::<u32>().ok()).filter(|i| *i < n);
    let mut used = vec![false; n as usize];
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(i) = rest.find(&open) {
        let after = &rest[i + open.len()..];
        let Some(k) = fixed(after) else { return format!("var {name}: array<vec4<u32>, {n}>;\n") };
        used[k as usize] = true;
        out.push_str(&rest[..i]);
        let _ = write!(out, "{name}{k}_");
        rest = &after[after.find(']').unwrap() + 1..];
    }
    out.push_str(rest);
    *text = out;
    used.iter().enumerate().filter(|(_, u)| **u).map(|(k, _)| format!("var {name}{k}_ = vec4u(0u);\n")).collect()
}

fn hex(v: u32) -> String {
    format!("0x{v:X}u")
}

impl Tr<'_> {
    fn src(&self, o: &Alu, s: &Src, g: &Group) -> String {
        let ch = CH[s.chan as usize & 3];
        let ar = format!("ar.{}", CH[(o.index & 3) as usize]);
        let v = match s.sel {
            0..=127 if s.rel => format!("R[u32(clamp({} + {ar}, 0, {}))].{ch}", s.sel, self.regs - 1),
            0..=127 => format!("R[{}].{ch}", s.sel),
            248 => "0u".into(),
            249 => hex(1f32.to_bits()),
            250 => "1u".into(),
            251 => "0xFFFFFFFFu".into(),
            252 => hex(0.5f32.to_bits()),
            253 => hex(g.lit[s.chan as usize & 3]),
            254 => format!("pv.{ch}"),
            255 => "ps".into(),
            256..=511 => {
                if s.rel {
                    format!("U.v[{}u + u32(clamp({} + {ar}, 0, 255))].{ch}", self.l.cfile_at, s.sel - 256)
                } else {
                    format!("U.v[{}u].{ch}", self.l.cfile_at + s.sel - 256)
                }
            }
            0x1_0000.. => {
                let (bank, idx) = ((s.sel >> 12 & 15) as usize, s.sel & 0xFFF);
                let (at, n) = self.l.blocks[bank];
                if s.rel {
                    format!("U.v[{at}u + u32(clamp({idx} + {ar}, 0, 4095))].{ch}")
                } else if idx < n {
                    format!("U.v[{}u].{ch}", at + idx)
                } else {
                    "0u".into()
                }
            }
            _ => "0u".into(),
        };
        let v = if s.abs { format!("({v} & 0x7FFFFFFFu)") } else { v };
        if s.neg {
            format!("({v} ^ 0x80000000u)")
        } else {
            v
        }
    }

    /// Condition d'un prédicat ou d'un rejet.
    fn test(op: u32, a: &str, b: &str) -> String {
        let f = |c: &str| format!("(F({a}) {c} F({b}))");
        let i = |c: &str| format!("(S({a}) {c} S({b}))");
        let u = |c: &str| format!("({a} {c} {b})");
        match op {
            0x1E | 0x40 => u(">"),
            0x1F | 0x41 => u(">="),
            0x20 | 0x2C | 0x28 => f("=="),
            0x21 | 0x2D | 0x29 => f(">"),
            0x22 | 0x2E | 0x2A => f(">="),
            0x23 | 0x2F | 0x2B => f("!="),
            0x24 => format!("(F({a}) == 1.0)"),
            0x25 => f("<="),
            0x26 => "false".into(),
            0x27 => format!("(F({a}) == 0.0)"),
            0x42 | 0x46 | 0x4A => u("=="),
            0x43 | 0x47 | 0x4B => i(">"),
            0x44 | 0x48 | 0x4C => i(">="),
            0x45 | 0x49 | 0x4D => u("!="),
            0x4E => i("<"),
            _ => i("<="),
        }
    }

    /// Résultat (u32) d'une opération ordinaire.
    fn alu(op: u32, a: &str, b: &str, c: &str) -> String {
        let t = |cnd: String| format!("select(0u, 0x3F800000u, {cnd})");
        let m = |cnd: String| format!("select(0u, 0xFFFFFFFFu, {cnd})");
        let fc = |x: &str| format!("(F({a}) {x} F({b}))");
        let ic = |x: &str| format!("(S({a}) {x} S({b}))");
        let uc = |x: &str| format!("({a} {x} {b})");
        let scale = ["1.0", "2.0", "4.0", "0.5"][(op & 3) as usize];
        match op {
            0x00 => format!("B(F({a}) + F({b}))"),
            0x01 => format!("B(mul0(F({a}), F({b})))"),
            0x02 => format!("B(F({a}) * F({b}))"),
            0x03 | 0x05 => format!("select({b}, {a}, F({a}) >= F({b}))"),
            0x04 | 0x06 => format!("select({b}, {a}, F({a}) < F({b}))"),
            0x08 => t(fc("==")),
            0x09 => t(fc(">")),
            0x0A => t(fc(">=")),
            0x0B => t(fc("!=")),
            0x0C => m(fc("==")),
            0x0D => m(fc(">")),
            0x0E => m(fc(">=")),
            0x0F => m(fc("!=")),
            0x10 => format!("B(F({a}) - floor(F({a})))"),
            0x11 => format!("B(trunc(F({a})))"),
            0x12 => format!("B(ceil(F({a})))"),
            0x13 => format!("B(round(F({a})))"),
            0x14 => format!("B(floor(F({a})))"),
            0x18 | 0x60 => format!("bitcast<u32>(clamp(S({a}), -256, 255))"),
            0x19 => a.to_string(),
            0x30 => uc("&"),
            0x31 => uc("|"),
            0x32 => uc("^"),
            0x33 => format!("(~{a})"),
            0x34 => uc("+"),
            0x35 => uc("-"),
            0x36 => format!("bitcast<u32>(max(S({a}), S({b})))"),
            0x37 => format!("bitcast<u32>(min(S({a}), S({b})))"),
            0x38 => format!("max({a}, {b})"),
            0x39 => format!("min({a}, {b})"),
            0x3A => m(uc("==")),
            0x3B => m(ic(">")),
            0x3C => m(ic(">=")),
            0x3D => m(uc("!=")),
            0x3E => m(uc(">")),
            0x3F => m(uc(">=")),
            0x1010..=0x1013 => format!("B((mul0(F({a}), F({b})) + F({c})) * {scale})"),
            0x1014..=0x1017 => format!("B((F({a}) * F({b}) + F({c})) * {scale})"),
            0x1018 => format!("select({c}, {b}, F({a}) == 0.0)"),
            0x1019 => format!("select({c}, {b}, F({a}) > 0.0)"),
            0x101A => format!("select({c}, {b}, F({a}) >= 0.0)"),
            0x101C => format!("select({c}, {b}, {a} == 0u)"),
            0x101D => format!("select({c}, {b}, S({a}) > 0)"),
            0x101E => format!("select({c}, {b}, S({a}) >= 0)"),
            // MUL_LIT : gardé par src2 (les valeurs non finies de src1 ne sont pas distinguées ici).
            0x100C..=0x100F => format!("B(select(mul0(F({a}), F({b})), -3.40282347e38, F({b}) <= -3.40282347e38 || !(F({c}) > 0.0)) * {scale})"),
            0x61 => format!("B(exp2(F({a})))"),
            0x62 => format!("B(noinf(log2(F({a}))))"),
            0x63 => format!("B(log2(F({a})))"),
            0x64 => format!("B(noinf(1.0 / F({a})))"),
            0x65 => format!("B(zinf(1.0 / F({a})))"),
            0x66 => format!("B(1.0 / F({a}))"),
            0x67 => format!("B(noinf(1.0 / sqrt(F({a}))))"),
            0x68 => format!("B(zinf(1.0 / sqrt(F({a}))))"),
            0x69 => format!("B(1.0 / sqrt(F({a})))"),
            0x6A => format!("B(sqrt(F({a})))"),
            0x6E => format!("B(sin(F({a})))"),
            0x6F => format!("B(cos(F({a})))"),
            0x6B => format!("bitcast<u32>(i32(F({a})))"),
            0x79 => format!("u32(F({a}))"),
            0x6C => format!("B(f32(S({a})))"),
            0x6D => format!("B(f32({a}))"),
            0x70 => format!("bitcast<u32>(S({a}) >> ({b} & 31u))"),
            0x71 => format!("({a} >> ({b} & 31u))"),
            0x72 => format!("({a} << ({b} & 31u))"),
            0x73 | 0x75 => format!("({a} * {b})"),
            0x74 => format!("mulhs({a}, {b})"),
            0x76 => format!("mulhu({a}, {b})"),
            0x77 => format!("reci({a})"),
            0x78 => format!("recu({a})"),
            0x15 => format!("mova(F({a}), false)"),
            0x16 => format!("mova(F({a}), true)"),
            _ => b.to_string(),
        }
    }

    /// Écriture sous masque.
    fn guarded(&mut self, mask: &str, stmt: &str) {
        if mask == "true" {
            let _ = writeln!(self.o, "{stmt}");
        } else {
            let _ = writeln!(self.o, "if ({mask}) {{ {stmt} }}");
        }
    }
    fn mask(&self) -> &'static str {
        if self.all {
            "true"
        } else {
            "m"
        }
    }

    fn group(&mut self, g: &Group, next: &mut Option<String>) {
        self.id += 1;
        let gid = self.id;
        self.ops += g.ops.len() as u32;
        let _ = writeln!(self.o, "{{");
        let n = g.ops.len();
        for (i, o) in g.ops.iter().enumerate() {
            for (k, name) in ["a", "b", "c"].iter().enumerate() {
                let e = self.src(o, &o.src[k], g);
                let _ = writeln!(self.o, "let {name}{i} = {e};");
            }
        }
        let vec_ops: Vec<usize> = (0..n).filter(|&i| !g.ops[i].trans).collect();
        // Réductions communes.
        for op in [0x50u32, 0x51, 0x53] {
            if !g.ops.iter().any(|o| o.op == op) {
                continue;
            }
            let js: Vec<usize> = vec_ops.iter().copied().filter(|&j| g.ops[j].op == op).collect();
            let e = match op {
                0x53 => js.iter().fold("F(0xFF800000u)".to_string(), |t, j| format!("max4(F(a{j}), {t})")),
                0x50 => js.iter().fold("0.0".to_string(), |t, j| format!("({t} + mul0(F(a{j}), F(b{j})))")),
                _ => js.iter().fold("0.0".to_string(), |t, j| format!("({t} + F(a{j}) * F(b{j}))")),
            };
            let _ = writeln!(self.o, "let red{op:x} = B({e});");
        }
        if g.ops.iter().any(|o| o.op == 0x52) {
            let by = |c: u32| vec_ops.iter().find(|&&j| g.ops[j].chan == c).map_or("0.0".to_string(), |j| format!("F(a{j})"));
            let _ = writeln!(self.o, "let cube = cubef({}, {}, {});", by(2), by(3), by(0));
        }
        let m = self.mask();
        let mut writes = Vec::new();
        let mut tail = String::new();
        for (i, o) in g.ops.iter().enumerate() {
            let lane = match (o.pred, m) {
                (2, "true") => "!pred".to_string(),
                (3, "true") => "pred".to_string(),
                (2, _) => "(m && !pred)".to_string(),
                (3, _) => "(m && pred)".to_string(),
                _ => m.to_string(),
            };
            let (a, b, c) = (format!("a{i}"), format!("b{i}"), format!("c{i}"));
            let mut r = if is_dot(o.op) || o.op == 0x53 {
                format!("red{:x}", o.op)
            } else if o.op == 0x52 {
                format!("B(cube.{})", CH[o.chan as usize])
            } else if is_pred(o.op) || is_kill(o.op) {
                let _ = writeln!(self.o, "let t{i} = {};", Self::test(o.op, &a, &b));
                if is_kill(o.op) {
                    let _ = writeln!(self.o, "killed = killed || (t{i} && {lane});");
                    format!("select(0u, 0x3F800000u, t{i})")
                } else {
                    if o.update_pred {
                        let _ = writeln!(tail, "pred = t{i};");
                    }
                    if o.update_exec {
                        *next = Some(format!("x{gid}_{i}"));
                        let _ = writeln!(tail, "x{gid}_{i} = t{i};");
                        self.o.insert_str(self.exec_at, &format!("var x{gid}_{i} = false;\n"));
                    }
                    let one = if o.op >= 0x42 || o.op < 0x20 { "1u" } else { "0x3F800000u" };
                    format!("select({one}, 0u, t{i})")
                }
            } else {
                Self::alu(o.op, &a, &b, &c)
            };
            if is_float(o.op) {
                let scaled = o.op < OP3 && o.omod != 0 && o.op != 0x52;
                let clamped = o.clamp && !(o.op == 0x52 && o.chan == 3);
                if scaled || clamped {
                    let mut f = format!("F({r})");
                    if scaled {
                        f = format!("({f} * {})", ["1.0", "2.0", "4.0", "0.5"][o.omod as usize]);
                    }
                    if clamped {
                        f = format!("sat({f})");
                    }
                    r = format!("B({f})");
                }
            }
            let _ = writeln!(self.o, "let r{i}: u32 = {r};");
            if matches!(o.op, 0x15 | 0x16 | 0x18) {
                let _ = writeln!(tail, "ar.{} = S(r{i});", CH[o.chan as usize]);
            }
            if o.trans {
                let _ = writeln!(tail, "ps = r{i};");
            } else {
                let _ = writeln!(tail, "pv.{} = r{i};", CH[o.chan as usize]);
            }
            if o.write {
                let d = if o.dst_rel { format!("R[u32(clamp({} + ar.{}, 0, {}))]", o.dst, CH[(o.index & 3) as usize], self.regs - 1) } else { format!("R[{}]", o.dst.min(self.regs - 1)) };
                writes.push((lane, format!("{d}.{} = r{i};", CH[o.chan as usize])));
            }
        }
        for (lane, w) in writes {
            self.guarded(&lane, &w);
        }
        self.o.push_str(&tail);
        let _ = writeln!(self.o, "}}");
    }

    fn tex(&mut self, t: &Tex) {
        self.id += 1;
        self.ops += 4;
        let sel = |k: usize| match t.src_sel[k] {
            s @ 0..=3 => format!("R[{}].{}", t.src.min(self.regs - 1), CH[s as usize]),
            5 => "0x3F800000u".to_string(),
            _ => "0u".to_string(),
        };
        let _ = writeln!(self.o, "{{\nlet ti = vec4u({}, {}, {}, {});\nlet tf = bitcast<vec4f>(ti);", sel(0), sel(1), sel(2), sel(3));
        if t.op == 0x0B || t.op == 0x0C {
            let _ = writeln!(self.o, "grad{} = tf.xyz;\n}}", t.op - 0x0B);
            return;
        }
        if t.op == 7 || t.op == 8 {
            let _ = writeln!(self.o, "let to = bitcast<vec4u>({}(tf));", if t.op == 7 { "dpdxFine" } else { "dpdyFine" });
        } else {
            let slot = self.l.slots.iter().position(|x| *x == (t.resource, t.sampler)).unwrap_or(0) as u32;
            let s = format!("{}u", SLOTS + SLOT * slot);
            let tx = format!("T{}", self.l.texs.iter().position(|x| *x == t.resource).unwrap_or(0));
            let raw = (t.raw[0] as u32) | (t.raw[1] as u32) << 1 | (t.raw[2] as u32) << 2;
            let off = format!("vec3f({:?}, {:?}, {:?})", t.off[0] as f32 * 0.5, t.off[1] as f32 * 0.5, t.off[2] as f32 * 0.5);
            // Réglages de la place : figés, ou lus dans les constantes.
            let sp = self.spec.get(slot as usize + 1).copied();
            let (cf, cl, sw) = match sp {
                Some(v) => {
                    let b = |at: u32| v >> at & 7;
                    (format!("0x{:X}u", v & 0xFF_FFFF), format!("vec2u({}u, {}u)", b(24), b(27)), format!("vec4u({}u, {}u, {}u, {}u)", b(30), b(33), b(36), b(39)))
                }
                None => (format!("U.v[{s} + 1u].w"), format!("U.v[{s} + 1u].xy"), format!("U.v[{s} + 4u]")),
            };
            let e = match t.op {
                3 => format!("bitcast<vec4u>(tld({tx}, {s}, {cf}, {sw}, vec4i(S(ti.x) + {}, S(ti.y) + {}, S(ti.z), S(ti.w))))", t.off[0] / 2, t.off[1] / 2),
                4 => format!("tinfo({s}, ti.x)"),
                6 => format!("bitcast<vec4u>(vec4f(max(lod, 0.0), lod, 0.0, 0.0))"),
                15 => format!("bitcast<vec4u>(tfetch4({tx}, {s}, {cf}, {cl}, {sw}, tf.xyz, {raw}u, {off}))"),
                _ => {
                    let kind = t.op & 7;
                    let mut lod = match kind {
                        1 | 5 => "tf.w".to_string(),
                        3 | 7 => "0.0".to_string(),
                        4 | 6 => format!("tlod({s}, {cf}, grad0, grad1, {raw}u)"),
                        _ => format!("tauto({s}, {cf}, dpdx(tf.xyz), dpdy(tf.xyz), {raw}u)"),
                    };
                    if matches!(kind, 2 | 6) {
                        lod = format!("({lod} + tf.w)");
                    }
                    if kind & 3 != 3 {
                        lod = format!("({lod} + {:?} + F(U.v[{s} + 2u].z))", t.bias as f32 / 16.0);
                    }
                    format!("bitcast<vec4u>(tsample({tx}, {s}, {cf}, {cl}, {sw}, tf.xyz, {raw}u, {off}, {lod}, {}, tf.w))", t.op & 8 != 0)
                }
            };
            if t.op == 6 {
                let _ = writeln!(self.o, "let lod = tlod({s}, {cf}, dpdx(tf.xyz), dpdy(tf.xyz), {raw}u);");
            }
            // Texture absente : noir opaque, sans sélection.
            let _ = match sp {
                Some(v) if v >> 62 & 1 != 0 => writeln!(self.o, "let to = vec4u(0u, 0u, 0u, 0x3F800000u);"),
                Some(_) => writeln!(self.o, "let to = {e};"),
                None => writeln!(self.o, "var to = vec4u(0u, 0u, 0u, 0x3F800000u);\nif (U.v[{s}].w != 0u) {{ to = {e}; }}"),
            };
        }
        let m = self.mask();
        let d = t.dst.min(self.regs - 1);
        for i in 0..4 {
            let v = match t.dst_sel[i] {
                s @ 0..=3 => format!("to.{}", CH[s as usize]),
                4 => "0u".to_string(),
                5 => "0x3F800000u".to_string(),
                _ => continue,
            };
            self.guarded(m, &format!("R[{d}].{} = {v};", CH[i]));
        }
        let _ = writeln!(self.o, "}}");
    }

    fn pop(&mut self, n: u32) {
        for _ in 0..n {
            if self.sp > 0 {
                self.sp -= 1;
                let _ = writeln!(self.o, "m = st{} && live;", self.sp);
            } else {
                let _ = writeln!(self.o, "m = live;");
            }
            self.all = false;
        }
    }
    fn push(&mut self) {
        if self.sp < 32 {
            let _ = writeln!(self.o, "st{} = {};", self.sp, self.mask());
            self.sp += 1;
            self.sp_max = self.sp_max.max(self.sp);
        }
    }

    /// Haut de la pile des masques (sa profondeur est la même pour tous les points).
    fn top(&self) -> String {
        if self.sp == 0 { "true".into() } else { format!("st{}", self.sp - 1) }
    }

    fn block(&mut self, mut i: usize) -> usize {
        while i < self.p.cf.len() {
            if self.ops > 6000 {
                self.err = Some("nuanceur trop long".into());
                return self.p.cf.len();
            }
            match &self.p.cf[i] {
                Cf::Alu { groups, push, pops, kind } => {
                    if *push {
                        self.push();
                    }
                    let _ = writeln!(self.o, "pv = vec4u(0u); ps = 0u; ar = vec4i(0); pred = true;");
                    let mut next = None;
                    self.exec_at = self.o.len();
                    // Clause sautée par les points masqués (elle n'a pas de dérivées).
                    let skip = !self.all && groups.len() > 1;
                    if skip {
                        let _ = writeln!(self.o, "if (m) {{");
                        self.all = true;
                    }
                    for g in groups {
                        self.group(g, &mut next);
                    }
                    if skip {
                        self.o.push_str("}\n");
                        self.all = false;
                    }
                    let m = self.mask();
                    if matches!(kind, 13 | 14) {
                        let _ = writeln!(self.o, "let before{} = {m};", self.id);
                    }
                    if let Some(x) = next {
                        let _ = writeln!(self.o, "m = {m} && {x};");
                        self.all = false;
                    }
                    match kind {
                        13 | 14 => {
                            let _ = writeln!(self.o, "{{ let gone = before{} && !{}; live = live && !gone;{} }}", self.id, self.mask(), if *kind == 14 { " broke = broke || gone;" } else { "" });
                        }
                        15 => {
                            let _ = writeln!(self.o, "m = {} && !{} && live;", self.top(), self.mask());
                            self.all = false;
                        }
                        _ => {}
                    }
                    self.pop(*pops);
                }
                Cf::Fetch(v) => {
                    for f in v {
                        if let Fetch::Tex(t) = f {
                            self.tex(t);
                        }
                    }
                }
                Cf::Export { ty, base, gpr, sel, burst } => {
                    let m = self.mask();
                    for n in 0..*burst {
                        let d = match (ty, base + n) {
                            (0, b @ 0..=7) => format!("col[{b}]"),
                            (0, 61) => "zout".to_string(),
                            _ => continue,
                        };
                        let r = ((gpr + n) & 127).min(self.regs - 1);
                        for j in 0..4 {
                            let v = match sel[j] {
                                s @ 0..=3 => format!("R[{r}].{}", CH[s as usize]),
                                4 => "0u".to_string(),
                                5 => "0x3F800000u".to_string(),
                                _ => continue,
                            };
                            self.guarded(m, &format!("{d}.{} = {v};", CH[j]));
                        }
                    }
                }
                Cf::Mem { .. } => {}
                Cf::LoopStart { count, konst } => {
                    self.id += 1;
                    let id = self.id;
                    let n = if *count { format!("(U.v[{}u].{} & 0xFFFu)", 2 + konst / 4, CH[(konst % 4) as usize]) } else { "4096u".to_string() };
                    let m = self.mask();
                    let _ = writeln!(self.o, "{{\nlet sm{id} = {m}; let sl{id} = live; let sb{id} = broke;\nlet n{id} = {n}; var al{id} = {m}; var k{id} = 0u;\nloop {{\nif (k{id} >= n{id} || !al{id}) {{ break; }}\nm = al{id}; live = al{id}; broke = false;");
                    let was = self.all;
                    self.all = false;
                    let sp = self.sp;
                    let end = self.block(i + 1);
                    if self.sp != sp {
                        self.err = Some("pile des masques changée par une boucle".into());
                        return self.p.cf.len();
                    }
                    let _ = writeln!(self.o, "al{id} = al{id} && !broke; k{id} += 1u;\n}}\nm = sm{id}; live = sl{id}; broke = sb{id};\n}}");
                    self.all = was;
                    i = end;
                }
                Cf::LoopEnd | Cf::Return => return i,
                Cf::Break => {
                    let _ = writeln!(self.o, "live = live && !{0}; broke = broke || {0}; m = false;", self.mask());
                    self.all = false;
                }
                Cf::Continue => {
                    let _ = writeln!(self.o, "live = live && !{}; m = false;", self.mask());
                    self.all = false;
                }
                Cf::Push => self.push(),
                Cf::Else { .. } => {
                    let _ = writeln!(self.o, "m = {} && !{} && live;", self.top(), self.mask());
                    self.all = false;
                }
                Cf::Pop { pops } => self.pop(*pops),
                Cf::Call(a) => {
                    if self.depth >= 8 {
                        self.err = Some("appels trop profonds".into());
                        return self.p.cf.len();
                    }
                    self.depth += 1;
                    self.block(*a as usize);
                    self.depth -= 1;
                }
                Cf::Emit { .. } => {}
                Cf::Kill => {
                    let _ = writeln!(self.o, "killed = killed || {};", self.mask());
                }
                Cf::Nop | Cf::Jump | Cf::CallFs => {}
            }
            i += 1;
        }
        i
    }
}

/// Module complet (sommets et pixels) d'un nuanceur employé d'une certaine façon. `p` None : sans nuanceur de pixels
/// (sorties nulles, comme le dessin logiciel).
pub fn module(p: Option<&Program>, l: &Layout, k: &Link) -> Result<String, String> {
    let empty = Program::default();
    let p = p.unwrap_or(&empty);
    let var = k.varyings();
    let mut regs = p.gprs.max(k.inputs.len() as u32).max(1);
    if let Some(r) = k.pos_gpr {
        regs = regs.max(r as u32 + 1);
    }
    if let Some((r, _)) = k.face {
        regs = regs.max(r as u32 + 1);
    }
    let regs = regs.min(128);
    let mut o = String::new();
    let _ = writeln!(o, "struct UB {{ v: array<vec4<u32>, {}> }}\n@group(0) @binding(0) var<uniform> U: UB;", l.total);
    for i in 0..l.texs.len() {
        let _ = writeln!(o, "@group(1) @binding({i}) var T{i}: texture_2d_array<f32>;");
    }
    o.push_str(LIB);
    o.push_str("fn max4(a: f32, t: f32) -> f32 { return select(t, a, a >= t); }\n");
    // Sommets : position déjà projetée ; entrées recopiées.
    let _ = writeln!(o, "struct VO {{\n@builtin(position) pos: vec4f,");
    let ty = |f: u8| if f & IN_FLAT != 0 { "vec4<u32>" } else { "vec4f" };
    for (n, (_, f)) in var.iter().enumerate() {
        let q = if f & IN_FLAT != 0 { "flat" } else if f & IN_LINEAR != 0 { "linear" } else { "perspective" };
        let _ = writeln!(o, "@location({n}) @interpolate({q}) p{n}: {},", ty(*f));
    }
    if k.zmode == 1 {
        let _ = writeln!(o, "@location({}) @interpolate(linear) zv: vec4f,", var.len());
    }
    let _ = writeln!(o, "}}\n@vertex fn vs(@location(0) pos: vec4f");
    for (n, (_, f)) in var.iter().enumerate() {
        let _ = writeln!(o, ", @location({}) a{n}: {}", n + 1, ty(*f));
    }
    if k.zmode == 1 {
        let _ = writeln!(o, ", @location({}) az: vec4f", var.len() + 1);
    }
    let _ = writeln!(o, ") -> VO {{\nvar o: VO;\no.pos = pos;");
    for n in 0..var.len() {
        let _ = writeln!(o, "o.p{n} = a{n};");
    }
    if k.zmode == 1 {
        let _ = writeln!(o, "o.zv = az;");
    }
    let _ = writeln!(o, "return o;\n}}");
    // Pixels.
    let void = k.outs.is_empty() && k.zmode == 0;
    if !void {
        let _ = writeln!(o, "struct FO {{");
        for n in 0..k.outs.len() {
            let _ = writeln!(o, "@location({n}) c{n}: vec4f,");
        }
        if k.zmode != 0 {
            let _ = writeln!(o, "@builtin(frag_depth) z: f32,");
        }
        let _ = writeln!(o, "}}");
    }
    let _ = writeln!(o, "@fragment fn fs(i: VO, @builtin(front_facing) ff: bool) {}{{", if void { "" } else { "-> FO " });
    let _ = writeln!(o, "var zout = vec4u(0u);\nvar pv = vec4u(0u); var ps = 0u; var ar = vec4i(0); var pred = true;\nvar m = true; var live = true; var broke = false; var killed = false;\nvar grad0 = vec3f(0.0); var grad1 = vec3f(0.0);");
    let head = std::mem::take(&mut o);
    let mut n = 0;
    for (r, f) in k.inputs.iter().enumerate().take(regs as usize) {
        if f & IN_PARAM != 0 {
            let _ = writeln!(o, "R[{r}] = {};", if f & IN_FLAT != 0 { format!("i.p{n}") } else { format!("bitcast<vec4u>(i.p{n})") });
            n += 1;
        } else {
            let d = [[0.0f32; 4], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0; 4]][(*f & 3) as usize].map(|v| hex(v.to_bits()));
            let _ = writeln!(o, "R[{r}] = vec4u({}, {}, {}, {});", d[0], d[1], d[2], d[3]);
        }
    }
    let scale = "f32(U.v[0].z)";
    let z = if k.zmode == 1 { "clamp(i.zv.x, F(U.v[1].x), F(U.v[1].y))" } else { "i.pos.z" };
    if let Some(r) = k.pos_gpr {
        let _ = writeln!(o, "R[{r}] = bitcast<vec4u>(vec4f(i.pos.xy / {scale}, {z}, i.pos.w));");
    }
    if let Some((r, c)) = k.face {
        let _ = writeln!(o, "R[{r}].{} = select(0xBF800000u, 0x3F800000u, ff);", CH[(c & 3) as usize]);
    }
    let mut t = Tr { p, l, spec: &k.spec, o: String::new(), all: true, depth: 0, id: 0, ops: 0, err: None, regs, exec_at: 0, sp: 0, sp_max: 0 };
    t.block(0);
    if let Some(e) = t.err {
        return Err(e);
    }
    for i in 0..t.sp_max {
        let _ = writeln!(o, "var st{i} = false;");
    }
    o.push_str(&t.o);
    if p.kill {
        let _ = writeln!(o, "if (killed) {{ discard; }}");
    }
    if k.alpha {
        let func = k.spec.first().map_or("U.v[0].y".to_string(), |f| format!("{f}u"));
        let _ = writeln!(o, "if (!cmpf({func}, F(col[0].w), F(U.v[0].x))) {{ discard; }}");
    }
    if void {
        let _ = writeln!(o, "}}");
        return Ok(finish(head, o, regs));
    }
    let _ = writeln!(o, "var o: FO;");
    for (n, (src, kind)) in k.outs.iter().enumerate() {
        let c = format!("bitcast<vec4f>(col[{}])", src.min(&7));
        if *kind == 1 {
            let _ = writeln!(o, "o.c{n} = floor(clamp({c}, vec4f(0.0), vec4f(1.0)) * 255.0 + 0.5) / 255.0;");
        } else if *kind == 2 {
            let _ = writeln!(o, "o.c{n} = floor(clamp({c}, vec4f(0.0), vec4f(1.0)) * vec4f(1023.0, 1023.0, 1023.0, 3.0) + 0.5) / vec4f(1023.0, 1023.0, 1023.0, 3.0);");
        } else {
            let _ = writeln!(o, "o.c{n} = {c};");
        }
    }
    match k.zmode {
        1 => {
            let _ = writeln!(o, "o.z = {z};");
        }
        2 => {
            let _ = writeln!(o, "o.z = clamp(F(zout.x), 0.0, 1.0);");
        }
        _ => {}
    }
    let _ = writeln!(o, "return o;\n}}");
    Ok(finish(head, o, regs))
}

fn finish(mut head: String, mut body: String, regs: u32) -> String {
    let r = split(&mut body, "R", regs);
    let c = split(&mut body, "col", 8);
    head.push_str(&r);
    head.push_str(&c);
    head.push_str(&body);
    head
}
