//! Programmes du processeur graphique : un par réglage des combineurs et des étages de texture (même calcul
//! que `ps::run` et `raster::stage`, en flottants 32 bits), plus les programmes utilitaires (effacement,
//! relecture, renvoi de la mémoire, affichage).
use std::fmt::Write;

/// Réglage d'un programme et de sa chaîne : combineurs (0..35), étages (35), entrées (36), drapeaux du
/// programme (37), mélange et masque (38), profondeur et stencil (39), masques du stencil (40), textures (41..45),
/// test alpha et brouillard (45).
pub const KEY: usize = 46;
pub type Key = [u32; KEY];
pub const K_STAGES: usize = 35;
pub const K_INPUT: usize = 36;
pub const K_FLAGS: usize = 37;
pub const K_BLEND: usize = 38;
pub const K_DEPTH: usize = 39;
pub const K_SMASK: usize = 40;
pub const K_TEX: usize = 41;
pub const K_TEST: usize = 45;

/// K_TEX, par étage : répétition en x (bits 0-2) et en y (bits 3-5) : 1 répétée, 2 en miroir, 3 bornée, 4 bordure ;
/// filtre linéaire, pixel écarté si l'alpha est nul, largeur puis hauteur puissances de deux ; faces (bits 10-12).
pub const T_LINEAR: u32 = 1 << 6;
pub const T_KILL: u32 = 1 << 7;
pub const T_POW2X: u32 = 1 << 8;
pub const T_POW2Y: u32 = 1 << 9;
pub const T_FACES_SHIFT: u32 = 10;
/// K_TEST : fonction du test alpha (bits 0-2, 7 : sans test), brouillard (bit 3).
pub const A_FOG: u32 = 8;

/// Drapeaux du programme : découpe par rectangles, profondeur bornée écrite par le programme, arrondi de la
/// sortie (bits 2-3 : 0 sur 8 bits, 1 sur 5-5-5, 2 sur 5-6-5, 3 aucun), alpha de sortie nul.
pub const F_CLIPS: u32 = 1;
pub const F_ZFRAG: u32 = 2;
pub const F_QUANT_SHIFT: u32 = 2;
pub const F_ALPHA0: u32 = 16;

/// K_BLEND : mélange (bit 0), facteurs (4 bits chacun, bits 1 et 5), équation (bits 9-11), masque RVBA
/// (bits 12-15), profondeur (bits 16-17 : 0 sans, 1 sur 16 bits, 2 sur 24 bits et stencil), profondeur bornée
/// par le matériel (bit 18), image sans alpha (bit 19).
pub const B_ON: u32 = 1;
pub const B_SF_SHIFT: u32 = 1;
pub const B_DF_SHIFT: u32 = 5;
pub const B_EQ_SHIFT: u32 = 9;
pub const B_MASK_SHIFT: u32 = 12;
pub const B_ZKIND_SHIFT: u32 = 16;
pub const B_UNCLIPPED: u32 = 1 << 18;
pub const B_NO_ALPHA: u32 = 1 << 19;

/// K_DEPTH : fonction (bits 0-2), écriture (bit 3), stencil (bit 4), sa fonction (bits 5-7), ses trois
/// opérations (3 bits chacune, bits 8, 11, 14).
pub const D_WRITE: u32 = 8;
pub const D_STENCIL: u32 = 16;
pub const D_SFUNC_SHIFT: u32 = 5;
pub const D_OPS_SHIFT: u32 = 8;

/// Octets du bloc de réglages d'un tracé, et d'un sommet (position, 6 vecteurs, brouillard).
pub const UNI: usize = 800;
pub const VSIZE: u64 = 116;

pub const COMMON: &str = r#"
struct U {
    vp: vec4<f32>,
    c0: array<vec4<f32>, 8>,
    c1: array<vec4<f32>, 8>,
    f0: vec4<f32>,
    f1: vec4<f32>,
    fogc: vec4<f32>,
    border: array<vec4<f32>, 4>,
    bump: array<vec4<f32>, 4>,
    bump2: array<vec4<f32>, 4>,
    tsize: array<vec4<f32>, 4>,
    tmode: array<vec4<u32>, 4>,
    misc: vec4<u32>,
    misc2: vec4<u32>,
    clips: array<vec4<i32>, 8>,
}
@group(0) @binding(0) var<uniform> u: U;
@group(1) @binding(0) var t0: texture_2d_array<f32>;
@group(1) @binding(1) var t1: texture_2d_array<f32>;
@group(1) @binding(2) var t2: texture_2d_array<f32>;
@group(1) @binding(3) var t3: texture_2d_array<f32>;

struct VIn {
    @location(0) pos: vec4<f32>,
    @location(1) d: vec4<f32>,
    @location(2) s: vec4<f32>,
    @location(3) a0: vec4<f32>,
    @location(4) a1: vec4<f32>,
    @location(5) a2: vec4<f32>,
    @location(6) a3: vec4<f32>,
    @location(7) fog: f32,
}
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) d: vec4<f32>,
    @location(1) s: vec4<f32>,
    @location(2) a0: vec4<f32>,
    @location(3) a1: vec4<f32>,
    @location(4) a2: vec4<f32>,
    @location(5) a3: vec4<f32>,
    @location(6) fog: f32,
    @location(7) @interpolate(linear) zf: f32,
}

const V0 = vec3<f32>(0.0);
const V1 = vec3<f32>(1.0);

@vertex
fn vs(v: VIn) -> VOut {
    var o: VOut;
    let w = v.pos.w;
    var z = 0.5;
    if u.vp.w == 0.0 {
        z = v.pos.z * u.vp.z;
    }
    o.zf = z;
    if u.vp.w == 2.0 {
        o.zf = v.pos.z * u.vp.z;
    }
    o.pos = vec4<f32>((v.pos.x * u.vp.x - 1.0) * w, (1.0 - v.pos.y * u.vp.y) * w, z * w, w);
    o.d = v.d;
    o.s = v.s;
    o.a0 = v.a0;
    o.a1 = v.a1;
    o.a2 = v.a2;
    o.a3 = v.a3;
    o.fog = v.fog;
    return o;
}
"#;

/// Coordonnée entière `v` ramenée dans la texture de `n` points (bordure : -1).
fn wrap(v: &str, n: &str, mode: u32, pow2: bool) -> String {
    match (mode, pow2) {
        (1, true) => format!("({v} & ({n} - 1))"),
        (1, false) => format!("((({v} % {n}) + {n}) % {n})"),
        // Miroir : la seconde moitié de la période, à l'envers.
        (2, true) => format!("min({v} & (2 * {n} - 1), 2 * {n} - 1 - ({v} & (2 * {n} - 1)))"),
        (2, false) => format!("min((({v} % (2 * {n})) + 2 * {n}) % (2 * {n}), 2 * {n} - 1 - (({v} % (2 * {n})) + 2 * {n}) % (2 * {n}))"),
        (4, _) => format!("select({v}, -1, {v} < 0 || {v} >= {n})"),
        _ => format!("clamp({v}, 0, {n} - 1)"),
    }
}

/// Lecture de la texture de l'étage `st`, réglages `t` (K_TEX) connus.
fn sampler(s: &mut String, st: usize, t: u32, cube: bool) {
    let (wx, wy) = if cube { (3, 3) } else { (t & 7, t >> 3 & 7) };
    let x = |v: &str| wrap(v, "n.x", wx, t & T_POW2X != 0);
    let y = |v: &str| wrap(v, "n.y", wy, t & T_POW2Y != 0);
    let load = |x: &str, y: &str| {
        if wx == 4 || wy == 4 {
            format!("select(textureLoad(t{st}, vec2<i32>(max({x}, 0), max({y}, 0)), face, 0), u.border[{st}], {x} < 0 || {y} < 0)")
        } else {
            format!("textureLoad(t{st}, vec2<i32>({x}, {y}), face, 0)")
        }
    };
    let _ = write!(s, "fn samp{st}(uv: vec2<f32>, face: i32) -> vec4<f32> {{\n    let p = clamp(uv * u.tsize[{st}].xy, vec2<f32>(-1.0e9), vec2<f32>(1.0e9));\n    let n = vec2<i32>(u.tsize[{st}].zw);\n");
    if t & T_LINEAR == 0 {
        let _ = write!(s, "    let f = vec2<i32>(floor(p));\n    let x = {};\n    let y = {};\n    return {};\n}}\n", x("f.x"), y("f.y"), load("x", "y"));
    } else {
        let _ = write!(
            s,
            "    let q = p - vec2<f32>(0.5);\n    let f0 = floor(q);\n    let fr = q - f0;\n    let i = vec2<i32>(f0);\n    let j = i + vec2<i32>(1);\n    let x0 = {};\n    let x1 = {};\n    let y0 = {};\n    let y1 = {};\n    let a = {};\n    let b = {};\n    let c = {};\n    let d = {};\n    let pp = a + (b - a) * fr.x;\n    let qq = c + (d - c) * fr.x;\n    return pp + (qq - pp) * fr.y;\n}}\n",
            x("i.x"),
            x("j.x"),
            y("i.y"),
            y("j.y"),
            load("x0", "y0"),
            load("x1", "y0"),
            load("x0", "y1"),
            load("x1", "y1")
        );
    }
    if cube {
        let _ = write!(
            s,
            r#"fn cube{st}(d: vec3<f32>) -> vec4<f32> {{
    let a = abs(d);
    var face = 0;
    var c = vec3<f32>(0.0);
    if a.x >= a.y && a.x >= a.z {{
        face = select(1, 0, d.x >= 0.0);
        c = vec3<f32>(select(d.z, -d.z, d.x >= 0.0), -d.y, a.x);
    }} else if a.y >= a.z {{
        face = select(3, 2, d.y >= 0.0);
        c = vec3<f32>(d.x, select(-d.z, d.z, d.y >= 0.0), a.y);
    }} else {{
        face = select(5, 4, d.z >= 0.0);
        c = vec3<f32>(select(-d.x, d.x, d.z >= 0.0), -d.y, a.z);
    }}
    if c.z == 0.0 {{
        return vec4<f32>(0.0);
    }}
    return samp{st}((c.xy / c.z + vec2<f32>(1.0)) * 0.5, min(face, {}));
}}
"#,
            (t >> T_FACES_SHIFT & 7).max(1) - 1
        );
    }
}

fn byte(w: u32, i: u32) -> u32 {
    w >> (24 - 8 * i) & 0xFF
}

/// Entrée d'un combineur après sa transformation ; `x` : expression, `v` : vecteur de trois voies.
fn map(m: u32, x: &str, v: bool) -> String {
    let z = if v { "V0" } else { "0.0" };
    let one = if v { "V1" } else { "1.0" };
    let p = format!("max({x}, {z})");
    match m {
        0 => p,
        1 => format!("(1.0 - min({p}, {one}))"),
        2 => format!("(({p} + {p}) - 1.0)"),
        3 => format!("(1.0 - ({p} + {p}))"),
        4 => format!("({p} - 0.5)"),
        5 => format!("(0.5 - {p})"),
        6 => x.to_string(),
        _ => format!("(-{x})"),
    }
}
fn scale(op: u32, x: &str, v: bool) -> String {
    let mut e = x.to_string();
    if op & 1 != 0 {
        e = format!("({e} - 0.5)");
    }
    match op >> 1 & 3 {
        1 => e = format!("({e} * 2.0)"),
        2 => e = format!("({e} * 4.0)"),
        3 => e = format!("({e} * 0.5)"),
        _ => {}
    }
    if v {
        format!("clamp({e}, -V1, V1)")
    } else {
        format!("clamp({e}, -1.0, 1.0)")
    }
}
fn rgb(b: u32) -> String {
    let r = b & 15;
    map(b >> 5, &if b & 16 != 0 { format!("vec3<f32>(r{r}.a)") } else { format!("r{r}.rgb") }, true)
}
fn alpha(b: u32) -> String {
    let r = b & 15;
    map(b >> 5, &if b & 16 != 0 { format!("r{r}.a") } else { format!("r{r}.b") }, false)
}
/// Entrée du combineur final.
fn fin(b: u32) -> String {
    let r = b & 15;
    let x = if b & 16 != 0 { format!("vec3<f32>(r{r}.a)") } else { format!("r{r}.rgb") };
    let p = format!("clamp({x}, V0, V1)");
    if b >> 5 & 1 != 0 {
        format!("(V1 - {p})")
    } else {
        p
    }
}

/// Programme complet du réglage `k`.
pub fn wgsl(k: &Key) -> String {
    let mut s = String::with_capacity(8192);
    s.push_str(COMMON);
    let flags = k[K_FLAGS];
    for st in 0..4usize {
        let mode = k[K_STAGES] >> (5 * st) & 31;
        if k[K_STAGES] >> (20 + st) & 1 != 0 && !matches!(mode, 0 | 4 | 5) {
            sampler(&mut s, st, k[K_TEX + st], mode == 3);
        }
    }
    s.push_str("struct FOut {\n    @location(0) c: vec4<f32>,\n");
    if flags & F_ZFRAG != 0 {
        s.push_str("    @builtin(frag_depth) z: f32,\n");
    }
    s.push_str("}\n@fragment\nfn fs(i: VOut) -> FOut {\n");
    if flags & F_CLIPS != 0 {
        s.push_str(
            "    let px = vec2<i32>(floor(i.pos.xy / f32(u.misc2.x)));\n    var inside = false;\n    for (var j = 0u; j < (u.misc.w & 255u); j++) {\n        let c = u.clips[j];\n        if px.x >= c.x && px.x < c.z && px.y >= c.y && px.y < c.w {\n            inside = true;\n        }\n    }\n    if inside == ((u.misc.w >> 8u) != 0u) {\n        discard;\n    }\n",
        );
    }
    s.push_str("    let r0 = vec4<f32>(0.0);\n    var r1 = vec4<f32>(0.0);\n    var r2 = vec4<f32>(0.0);\n");
    s.push_str("    var r3 = vec4<f32>(u.fogc.rgb, 1.0);\n");
    if k[K_TEST] & A_FOG != 0 {
        s.push_str("    r3.a = clamp(i.fog, 0.0, 1.0);\n");
    }
    s.push_str("    var r4 = clamp(i.d, vec4<f32>(0.0), vec4<f32>(1.0));\n    var r5 = clamp(i.s, vec4<f32>(0.0), vec4<f32>(1.0));\n");
    s.push_str("    var r6 = vec4<f32>(0.0);\n    var r7 = vec4<f32>(0.0);\n    ");
    // Pixel écarté par un étage : la variable n'existe que si un étage peut le faire (sans elle, le matériel trie
    // les pixels cachés avant le programme).
    let kills = (0..4).any(|st| k[K_STAGES] >> (5 * st) & 31 == 5 || k[K_STAGES] >> (20 + st) & 1 != 0 && k[K_TEX + st] & T_KILL != 0);
    if kills {
        s.push_str("    var kill = false;\n");
    }
    let input = k[K_INPUT];
    for st in 0..4usize {
        let mode = k[K_STAGES] >> (5 * st) & 31;
        let has = k[K_STAGES] >> (20 + st) & 1 != 0;
        let r = 8 + st;
        let none = "vec4<f32>(0.0, 0.0, 0.0, 1.0)".to_string();
        let f2 = |uv: String| if has { format!("samp{st}({uv}, 0)") } else { none.clone() };
        let q = format!("select(1.0, i.a{st}.w, i.a{st}.w != 0.0)");
        let e = match mode {
            0 => none.clone(),
            1 | 2 => f2(format!("i.a{st}.xy / {q}")),
            3 => {
                if has {
                    format!("cube{st}(i.a{st}.xyz)")
                } else {
                    none.clone()
                }
            }
            4 => format!("clamp(i.a{st}, vec4<f32>(0.0), vec4<f32>(1.0))"),
            5 => {
                let _ = writeln!(s, "    if any(i.a{st} < vec4<f32>(0.0)) {{\n        kill = true;\n    }}");
                "vec4<f32>(0.0)".to_string()
            }
            6 | 7 => {
                let p = match st {
                    1 => 0,
                    2 => (input >> 16 & 1) as usize,
                    _ => (input >> 20 & 3) as usize,
                };
                // Étage pas encore calculé (réglage sans objet) : registre nul.
                let p = if p < st { format!("r{}", 8 + p) } else { "r0".to_string() };
                let _ = writeln!(s, "    let du{st} = {p}.b * 2.0 - 1.0;\n    let dv{st} = {p}.g * 2.0 - 1.0;\n    let m{st} = u.bump[{st}];");
                let mut e = f2(format!("vec2<f32>(i.a{st}.x / {q} + m{st}.x * du{st} + m{st}.z * dv{st}, i.a{st}.y / {q} + m{st}.y * du{st} + m{st}.w * dv{st})"));
                if mode == 7 {
                    let _ = writeln!(s, "    let lu{st} = clamp({p}.r * u.bump2[{st}].x + u.bump2[{st}].y, 0.0, 1.0);\n    let bt{st} = {e};");
                    e = format!("vec4<f32>(bt{st}.rgb * lu{st}, bt{st}.a)");
                }
                e
            }
            0xF | 0x10 => {
                let p = if st == 0 { "r0".to_string() } else { format!("r{}", 7 + st) };
                f2(if mode == 0xF { format!("{p}.ar") } else { format!("{p}.gb") })
            }
            _ => f2(format!("i.a{st}.xy")),
        };
        let _ = writeln!(s, "    var r{r} = {e};");
        if has && k[K_TEX + st] & T_KILL != 0 {
            let _ = writeln!(s, "    if r{r}.a == 0.0 {{\n        kill = true;\n    }}");
        }
    }
    if kills {
        s.push_str("    if kill {\n        discard;\n    }\n");
    }
    s.push_str("    var r12 = vec4<f32>(0.0, 0.0, 0.0, r8.a);\n    var r13 = vec4<f32>(0.0);\n    var r14 = vec4<f32>(0.0);\n    var r15 = vec4<f32>(0.0);\n");
    let control = k[32];
    let n = (control & 15).min(8) as usize;
    for st in 0..n {
        let (ci, co, ai, ao) = (k[st], k[8 + st], k[16 + st], k[24 + st]);
        let i0 = if control & 0x1000 != 0 { st } else { 0 };
        let i1 = if control & 0x10000 != 0 { st } else { 0 };
        let _ = writeln!(s, "    r1 = u.c0[{i0}];\n    r2 = u.c1[{i1}];");
        let p = format!("s{st}");
        if (co | ao) >> 14 & 1 != 0 {
            let _ = writeln!(s, "    let {p}mux = r12.a >= 0.5;");
        }
        let uses_color = co & 0xFFF != 0;
        let uses_alpha = ao & 0xFFF != 0;
        if uses_color {
            for (j, n) in ["a", "b", "c", "d"].iter().enumerate() {
                let _ = writeln!(s, "    let {p}{n} = {};", rgb(byte(ci, j as u32)));
            }
            for (name, x, y, dot) in [("ab", "a", "b", co >> 13 & 1 != 0), ("cd", "c", "d", co >> 12 & 1 != 0)] {
                if dot {
                    let _ = writeln!(s, "    let {p}t{name} = {p}{x} * {p}{y};\n    let {p}{name} = vec3<f32>(({p}t{name}.x + {p}t{name}.y) + {p}t{name}.z);");
                } else {
                    let _ = writeln!(s, "    let {p}{name} = {p}{x} * {p}{y};");
                }
            }
            if co >> 14 & 1 != 0 {
                let _ = writeln!(s, "    let {p}sum = select({p}ab, {p}cd, {p}mux);");
            } else {
                let _ = writeln!(s, "    let {p}sum = {p}ab + {p}cd;");
            }
        }
        if uses_alpha {
            for (j, n) in ["a", "b", "c", "d"].iter().enumerate() {
                let _ = writeln!(s, "    let {p}x{n} = {};", alpha(byte(ai, j as u32)));
            }
            let _ = writeln!(s, "    let {p}xab = {p}xa * {p}xb;\n    let {p}xcd = {p}xc * {p}xd;");
            if ao >> 14 & 1 != 0 {
                let _ = writeln!(s, "    let {p}xsum = select({p}xab, {p}xcd, {p}mux);");
            } else {
                let _ = writeln!(s, "    let {p}xsum = {p}xab + {p}xcd;");
            }
        }
        // Écritures : toutes les entrées sont déjà lues.
        if uses_color {
            let op = co >> 15 & 7;
            for (name, at, blue) in [("cd", 0, co >> 18 & 1 != 0), ("ab", 4, co >> 19 & 1 != 0), ("sum", 8, false)] {
                let d = co >> at & 15;
                if d == 0 {
                    continue;
                }
                let _ = writeln!(s, "    let {p}w{name} = {};", scale(op, &format!("{p}{name}"), true));
                if blue {
                    let _ = writeln!(s, "    r{d} = vec4<f32>({p}w{name}, {p}w{name}.b);");
                } else {
                    let _ = writeln!(s, "    r{d} = vec4<f32>({p}w{name}, r{d}.a);");
                }
            }
        }
        if uses_alpha {
            let op = ao >> 15 & 7;
            for (name, at) in [("xcd", 0), ("xab", 4), ("xsum", 8)] {
                let d = ao >> at & 15;
                if d == 0 {
                    continue;
                }
                let _ = writeln!(s, "    r{d}.a = {};", scale(op, &format!("{p}{name}"), false));
            }
        }
    }
    s.push_str("    r1 = u.f0;\n    r2 = u.f1;\n");
    let (fin0, fin1) = (k[33], k[34]);
    if fin0 == 0 && fin1 == 0 {
        s.push_str("    var o = clamp(r12, vec4<f32>(0.0), vec4<f32>(1.0));\n");
    } else {
        let fl = byte(fin1, 3);
        let _ = writeln!(s, "    let fe = {};\n    let ff = {};", fin(byte(fin1, 0)), fin(byte(fin1, 1)));
        let side = |r: u32, inv: bool| if inv { format!("(V1 - clamp(r{r}.rgb, V0, V1))") } else { format!("max(r{r}.rgb, V0)") };
        let _ = writeln!(s, "    let fsum = {} + {};", side(12, fl & 0x20 != 0), side(5, fl & 0x40 != 0));
        s.push_str("    r15 = vec4<f32>(fe * ff, 0.0);\n");
        if fl & 0x80 != 0 {
            s.push_str("    r14 = vec4<f32>(min(fsum, V1), 0.0);\n");
        } else {
            s.push_str("    r14 = vec4<f32>(fsum, 0.0);\n");
        }
        for (j, n) in ["a", "b", "c", "d"].iter().enumerate() {
            let _ = writeln!(s, "    let f{n} = {};", fin(byte(fin0, j as u32)));
        }
        let g = byte(fin1, 2);
        let gr = g & 15;
        let gx = if g & 16 != 0 { format!("r{gr}.a") } else { format!("r{gr}.b") };
        let ga = if g >> 5 & 1 != 0 { format!("(1.0 - clamp({gx}, 0.0, 1.0))") } else { format!("clamp({gx}, 0.0, 1.0)") };
        let _ = writeln!(s, "    var o = vec4<f32>(clamp((fa * fb + (V1 - fa) * fc) + fd, V0, V1), {ga});");
    }
    // Test alpha : entiers sur 8 bits, comme le dessin logiciel.
    let test = k[K_TEST] & 7;
    if test != 7 {
        let op = ["", "<", "==", "<=", ">", "!=", ">="][test as usize];
        if test == 0 {
            s.push_str("    discard;\n");
        } else {
            let _ = write!(s, "    if !(u32(o.a * 255.0 + 0.5) {op} u.misc.y) {{\n        discard;\n    }}\n");
        }
    }
    match flags >> F_QUANT_SHIFT & 3 {
        0 => s.push_str("    o = floor(o * 255.0 + vec4<f32>(0.5)) / 255.0;\n"),
        1 => s.push_str("    o = vec4<f32>(floor(o.rgb * 31.0 + vec3<f32>(0.5)) / 31.0, o.a);\n"),
        2 => s.push_str("    o = vec4<f32>(floor(o.rgb * vec3<f32>(31.0, 63.0, 31.0) + vec3<f32>(0.5)) / vec3<f32>(31.0, 63.0, 31.0), o.a);\n"),
        _ => {}
    }
    if flags & F_ALPHA0 != 0 {
        s.push_str("    o.a = 0.0;\n");
    }
    s.push_str("    var out: FOut;\n    out.c = o;\n");
    if flags & F_ZFRAG != 0 {
        s.push_str("    out.z = clamp(i.zf, 0.0, 1.0);\n");
    }
    s.push_str("    return out;\n}\n");
    s
}

/// Effacement : triangle couvrant, couleur de `b.x` (octets r, v, b, a), profondeur de `a.x` ; le stencil vient
/// de la référence.
pub const CLEAR: &str = r#"
struct P {
    a: vec4<f32>,
    b: vec4<u32>,
}
@group(0) @binding(0) var<uniform> p: P;
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, p.a.x, 1.0);
}
@fragment
fn clear_c() -> @location(0) vec4<f32> {
    return vec4<f32>(f32(p.b.x & 255u), f32((p.b.x >> 8u) & 255u), f32((p.b.x >> 16u) & 255u), f32(p.b.x >> 24u)) / 255.0;
}
"#;

/// Relecture et renvoi de la mémoire (triangle couvrant ; b.x : agrandissement, b.y : profondeur sur 16 bits).
pub const UTIL: &str = r#"
struct P {
    a: vec4<f32>,
    b: vec4<u32>,
}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dep: texture_depth_2d;
@group(0) @binding(3) var sten: texture_2d<u32>;
@group(0) @binding(4) var srcu: texture_2d<u32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}
// Relecture : pixel de la console recopié à l'échelle 1.
@fragment
fn read_c(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let k = i32(p.b.x);
    return textureLoad(src, vec2<i32>(pos.xy) * k + vec2<i32>(k / 2), 0);
}
// Profondeur et stencil en octets : mot de 32 bits (profondeur << 8 | stencil) ou de 16 bits.
@fragment
fn read_z(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let k = i32(p.b.x);
    let at = vec2<i32>(pos.xy) * k + vec2<i32>(k / 2);
    let d = textureLoad(dep, at, 0);
    if p.b.y == 1u {
        let v = min(u32(round(d * 65536.0)), 65535u);
        return vec4<f32>(f32(v & 255u), f32(v >> 8u), 0.0, 0.0) / 255.0;
    }
    let v = min(u32(round(d * 16777216.0)), 16777215u);
    let s = textureLoad(sten, at, 0).x;
    return vec4<f32>(f32(s & 255u), f32(v & 255u), f32((v >> 8u) & 255u), f32(v >> 16u)) / 255.0;
}
// Renvoi de la mémoire : image (au plus proche, agrandie), profondeur, bit du stencil.
@fragment
fn up_c(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let k = f32(p.b.x);
    return textureLoad(src, vec2<i32>(pos.xy / k), 0);
}
@fragment
fn up_z(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    let k = f32(p.b.x);
    let v = textureLoad(srcu, vec2<i32>(pos.xy / k), 0).x;
    if p.b.y == 1u {
        return f32(v & 0xFFFFu) * (1.0 / 65536.0);
    }
    return f32(v >> 8u) * (1.0 / 16777216.0);
}
@fragment
fn up_s(@builtin(position) pos: vec4<f32>) {
    let k = f32(p.b.x);
    let v = textureLoad(srcu, vec2<i32>(pos.xy / k), 0).x;
    if (v & p.b.z) == 0u {
        discard;
    }
}
"#;

/// Affichage : image (agrandie) recopiée dans le tampon de la vue, en 0xAABBGGRR, table de couleurs comprise.
/// `bits` : 0 image sur 8 bits par voie, 1 sur 5-5-5, 2 sur 5-6-5 (étendues comme `scan_out`) ; `sw`, `sh` :
/// taille de la texture (noir au-delà).
pub const SHOW: &str = r#"
struct P {
    w: u32,
    h: u32,
    lut_on: u32,
    bits: u32,
    sw: u32,
    sh: u32,
    pad0: u32,
    pad1: u32,
}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<storage, read> lut: array<u32, 256>;

@compute @workgroup_size(8, 8)
fn show(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.w || id.y >= p.h {
        return;
    }
    if id.x >= p.sw || id.y >= p.sh {
        out[id.y * p.w + id.x] = 0xFF000000u;
        return;
    }
    let c = textureLoad(src, vec2<i32>(id.xy), 0);
    var v = vec3<u32>(c.rgb * 255.0 + vec3<f32>(0.5));
    if p.bits != 0u {
        var m = vec3<u32>(31u, 31u, 31u);
        if p.bits == 2u {
            m.y = 63u;
        }
        v = vec3<u32>(c.rgb * vec3<f32>(m) + vec3<f32>(0.5)) * 255u / m;
    }
    if p.lut_on != 0u {
        v = vec3<u32>(lut[v.x] & 255u, (lut[v.y] >> 8u) & 255u, (lut[v.z] >> 16u) & 255u);
    }
    out[id.y * p.w + id.x] = v.x | (v.y << 8u) | (v.z << 16u) | 0xFF000000u;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Les programmes sont acceptés par naga, pour des réglages au hasard.
    #[test]
    fn programmes_valides() {
        let mut x = 0x1234_5678_9ABC_DEF1u64;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as u32
        };
        let check = |src: &str| {
            let m = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}\n{src}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
        };
        check(CLEAR);
        check(UTIL);
        check(SHOW);
        for _ in 0..300 {
            let mut k: Key = [0; KEY];
            for v in k.iter_mut().take(35) {
                *v = rnd();
            }
            for j in 0..8 {
                k[8 + j] &= 0xF_FFFF;
                k[24 + j] &= 0x3_FFFF;
            }
            k[32] = (1 + rnd() % 8) | rnd() & 0x11000;
            if rnd() % 6 == 0 {
                k[33] = 0;
                k[34] = 0;
            }
            let modes = [0, 1, 2, 3, 4, 5, 6, 7, 0xF, 0x10, 0x11];
            k[K_STAGES] = (0..4).map(|s| modes[(rnd() % 11) as usize] << (5 * s)).sum::<u32>() | (rnd() & 15) << 20;
            k[K_INPUT] = rnd() & 0x31_0000;
            k[K_FLAGS] = rnd() & 31;
            for st in 0..4 {
                k[K_TEX + st] = 1 + rnd() % 4 | (1 + rnd() % 4) << 3 | rnd() & 0x3C0 | (1 + rnd() % 6) << T_FACES_SHIFT;
            }
            k[K_TEST] = rnd() & 15;
            check(&wgsl(&k));
        }
    }
}
