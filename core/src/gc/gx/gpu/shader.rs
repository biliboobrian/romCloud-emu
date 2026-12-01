//! Programmes de dessin (WGSL) : un par réglage des combineurs (`spec`), et un programme général (`uber`) qui lit le
//! réglage dans un tampon, employé pendant que l'autre se compile. Les calculs sont ceux de `tev::reference` et de
//! `raster` (entiers), sauf ce que fait le matériel : interpolation, filtrage, mélange.
use std::fmt::Write;

/// Mots d'un réglage : 4 par étage (couleur, alpha, sources, indirect), puis les réglages communs.
pub const KW: usize = 72;
pub type Key = [u32; KW];

/// Mots communs : n, test d'alpha, indirect ; textures indirectes ; genres des unités ; sommets ; brouillard et
/// profondeur tirée d'une texture ; écriture ; test de profondeur ; genre de programme.
pub const G_TEV: usize = 64;
pub const G_IREF: usize = 65;
pub const G_UNITS: usize = 66;
pub const G_LAYOUT: usize = 67;
pub const G_FOG: usize = 68;
pub const G_OUT: usize = 69;
pub const G_DEPTH: usize = 70;
pub const G_FLAGS: usize = 71;

// G_LAYOUT : canaux (2 bits), générateurs (4 bits), filtrage calculé (essais).
pub const L_EXACT: u32 = 1 << 6;
// G_OUT : format (3 bits), puis :
pub const O_WC: u32 = 1 << 3;
pub const O_WA: u32 = 1 << 4;
pub const O_BLEND: u32 = 1 << 5;
pub const O_SUB: u32 = 1 << 6;
pub const O_LOGIC: u32 = 1 << 7;
/// Alpha écrit constant.
pub const O_CONSTA: u32 = 1 << 8;
/// Deux sources : alpha calculé pour le mélange, alpha écrit à part.
pub const O_DUAL: u32 = 1 << 9;
/// Mélange fait par le programme, sur une copie de l'image.
pub const O_DST: u32 = 1 << 10;
// Bits 11-13 : facteur source ; 14-16 : facteur destination ; 17-20 : opération logique.
// G_DEPTH : actif, fonction (3 bits), écriture, puis test avant le programme, boîte englobante suivie.
pub const D_ON: u32 = 1;
pub const D_WRITE: u32 = 1 << 4;
pub const D_EARLY: u32 = 1 << 5;
pub const D_BBOX: u32 = 1 << 6;
pub const F_UBER: u32 = 1;

pub fn stage_map(k: &Key, i: usize) -> Option<usize> {
    let w = k[4 * i + 2];
    (w >> 13 & 1 != 0).then_some((w >> 14 & 7) as usize)
}
pub fn stages(k: &Key) -> usize {
    (k[G_TEV] & 31) as usize
}
pub fn ngen(k: &Key) -> usize {
    (k[G_LAYOUT] >> 2 & 15) as usize
}
pub fn nchan(k: &Key) -> usize {
    (k[G_LAYOUT] & 3) as usize
}
/// Mots de 32 bits par sommet.
pub fn stride(k: &Key) -> usize {
    3 + nchan(k) + 3 * ngen(k)
}

/// Le test d'alpha ne rejette jamais rien ?
pub fn alpha_always(k: &Key) -> bool {
    let w = k[G_TEV];
    let (a, b, op) = (w >> 5 & 7, w >> 8 & 7, w >> 11 & 3);
    match op {
        0 => a == 7 && b == 7,
        1 => a == 7 || b == 7,
        _ => false,
    }
}

/// Réglage du programme général qui remplace celui-ci : combineurs, textures, brouillard lus dans un tampon.
pub fn uber_of(k: &Key) -> Key {
    let mut u = [0; KW];
    u[G_LAYOUT] = k[G_LAYOUT];
    u[G_OUT] = k[G_OUT];
    u[G_DEPTH] = k[G_DEPTH];
    u[G_FOG] = k[G_FOG] & 3 << 5;
    // Le test d'alpha rejette-t-il ?
    u[G_TEV] = alpha_always(k) as u32;
    u[G_FLAGS] = F_UBER;
    u
}

/// Genre d'une unité (4 bits) : filtre (0 plus proche, 1 linéaire, 2 agrandi linéaire et réduit plus proche, 3 l'inverse),
/// niveaux (0 un seul, 1 le plus proche, 2 mélange) << 2.
pub fn unit_mode(linear_mag: bool, min: u32, levels: usize) -> u32 {
    let f = match (linear_mag, min & 4 != 0) {
        (false, false) => 0,
        (true, true) => 1,
        (true, false) => 2,
        (false, true) => 3,
    };
    let mip = if levels <= 1 { 0 } else { (min & 3).min(2) };
    f | mip << 2
}

fn swizzle(v: &str, s: u32) -> String {
    if s & 255 == 0xE4 {
        return v.to_string();
    }
    let c = ["x", "y", "z", "w"];
    format!("{v}.{}{}{}{}", c[(s & 3) as usize], c[(s >> 2 & 3) as usize], c[(s >> 4 & 3) as usize], c[(s >> 6 & 3) as usize])
}

/// Combinaison d'un étage : texte d'une valeur (`n` composantes : 3 ou 1).
fn combine(e: u32, n: usize, a: &str, b: &str, c: &str, d: &str) -> String {
    let (bias, op, sc) = (e >> 16 & 3, e >> 18 & 1, e >> 20 & 3);
    let sh = [0, 1, 2, 0][sc as usize];
    let (vu, zero) = if n == 3 { ("vec3<u32>", "vec3<i32>(0)") } else { ("u32", "0") };
    let shl = |s: String| if sh == 0 { s } else { format!("(({s}) << {vu}({sh}u))") };
    let t = if a == zero && (c == zero || b == zero) {
        String::new()
    } else {
        let m = if c == zero {
            format!("{a} * 256")
        } else if a == zero {
            format!("{b} * ({c} + ({c} >> {vu}(7u)))")
        } else {
            format!("({a} * 256 + ({b} - {a}) * ({c} + ({c} >> {vu}(7u))))")
        };
        let round = if sc == 3 { 0 } else if op != 0 { 127 } else { 128 };
        format!("(({} + {round}) >> {vu}(8u))", shl(m))
    };
    let bv = [0, 128, -128, 0][bias as usize];
    let dd = shl(if bv == 0 { d.to_string() } else { format!("({d} + {bv})") });
    let v = match (t.is_empty(), op != 0) {
        (true, _) => dd,
        (_, true) => format!("({dd} - {t})"),
        _ => format!("({dd} + {t})"),
    };
    if sc == 3 {
        format!("({v} >> {vu}(1u))")
    } else {
        v
    }
}

fn clamp(e: u32, n: usize, v: &str) -> String {
    let (lo, hi) = if e >> 19 & 1 != 0 { (0, 255) } else { (-1024, 1023) };
    if n == 3 {
        format!("clamp({v}, vec3<i32>({lo}), vec3<i32>({hi}))")
    } else {
        format!("clamp({v}, {lo}, {hi})")
    }
}

/// Lecture d'une unité aux coordonnées `st` (entiers, 1/128 de texel) : texte de la couleur.
fn sample(out: &mut String, k: &Key, m: usize, st: &str) -> String {
    let mode = k[G_UNITS] >> (4 * m) & 15;
    let (f, mip) = (mode & 3, mode >> 2);
    let exact = k[G_LAYOUT] & L_EXACT != 0;
    let lin = |l: &str| if exact { format!("bili2(t{m}, {st}, {l}, {m})") } else { format!("filt(t{m}, s{m}, {st}, {l}, {m})") };
    let near = |l: &str| format!("near2(t{m}, {st}, {l}, {m})");
    if f < 2 && mip == 0 {
        return if f == 1 { lin("0") } else { near("0") };
    }
    let id = out.len();
    writeln!(out, "    let lod{id} = lodof(dpdxCoarse(vec2<f32>({st})), dpdyCoarse(vec2<f32>({st})), u.lodi[{m}].x);").unwrap();
    writeln!(out, "    let lv{id} = level(lod{id}, {m}, {mip}u);").unwrap();
    let l = format!("lv{id}");
    match f {
        0 => near(&l),
        1 => lin(&l),
        _ => {
            writeln!(out, "    var tv{id}: vec4<i32>;\n    if (lod{id} <= 0) == {} {{ tv{id} = {}; }} else {{ tv{id} = {}; }}", f == 2, lin(&l), near(&l)).unwrap();
            format!("tv{id}")
        }
    }
}

/// Fin commune : test d'alpha fait, `o` = couleur calculée.
fn finish(s: &mut String, k: &Key) {
    let w = k[G_OUT];
    let fmt = w & 7;
    let dual = w & O_DUAL != 0;
    if k[G_DEPTH] & D_BBOX != 0 {
        s.push_str("    let pb = vec2<i32>(i.pos.xy * u.fogf.z);\n    if pb.x < atomicLoad(&bb[0]) { atomicMin(&bb[0], pb.x); }\n    if pb.x > atomicLoad(&bb[1]) { atomicMax(&bb[1], pb.x); }\n    if pb.y < atomicLoad(&bb[2]) { atomicMin(&bb[2], pb.y); }\n    if pb.y > atomicLoad(&bb[3]) { atomicMax(&bb[3], pb.y); }\n");
    }
    let blend = w & O_BLEND != 0;
    if w & O_DST != 0 {
        s.push_str("    let d = byte4(textureLoad(dst, vec2<i32>(i.pos.xy), 0));\n");
        if blend && w & O_SUB != 0 {
            s.push_str("    var p = max(d - o, vec4<i32>(0));\n");
        } else if blend {
            writeln!(s, "    var p = min((o * fac({}u, o, d, d) + d * fac({}u, o, d, o)) >> vec4<u32>(8u), vec4<i32>(255));", w >> 11 & 7, w >> 14 & 7).unwrap();
        } else if w & O_LOGIC != 0 {
            writeln!(s, "    var p = logic({}u, o, d);", w >> 17 & 15).unwrap();
        } else {
            s.push_str("    var p = o;\n");
        }
        if w & O_CONSTA != 0 {
            s.push_str("    p.a = u.refs.z;\n");
        }
        writeln!(s, "    p = quant(p, {fmt}u);").unwrap();
        if w & O_WC == 0 {
            s.push_str("    p = vec4<i32>(d.rgb, p.a);\n");
        }
        if w & O_WA == 0 {
            s.push_str("    p.a = d.a;\n");
        }
        s.push_str("    r_.c = vec4<f32>(p) / 255.0;\n");
        return;
    }
    if w & O_LOGIC != 0 && !blend {
        writeln!(s, "    o = logic({}u, o, o);", w >> 17 & 15).unwrap();
    }
    if blend && dual {
        s.push_str("    r_.c1 = vec4<f32>(f32(o.a) / 255.0);\n");
    }
    s.push_str("    var p = o;\n");
    if w & O_CONSTA != 0 {
        s.push_str("    p.a = u.refs.z;\n");
    }
    if blend {
        // Le mélange se fait dans les 8 bits de l'image ; seule une source sans mélange est arrondie au format.
        if fmt != 1 && w & O_WA != 0 {
            s.push_str("    p.a = 255;\n");
        } else if w & O_CONSTA != 0 {
            s.push_str("    p.a = (p.a & 252) | (p.a >> 6u);\n");
        }
    } else {
        writeln!(s, "    p = quant(p, {fmt}u);").unwrap();
    }
    s.push_str("    r_.c = vec4<f32>(p) / 255.0;\n");
}

/// Texte WGSL complet du réglage.
pub fn wgsl(k: &Key) -> String {
    let uber = k[G_FLAGS] & F_UBER != 0;
    let mut s = String::with_capacity(24 << 10);
    let dual = k[G_OUT] & O_DUAL != 0;
    if dual {
        s.push_str("enable dual_source_blending;\n");
    }
    s.push_str("diagnostic(off, derivative_uniformity);\n");
    s.push_str(include_str!("lib.wgsl"));
    if k[G_DEPTH] & D_BBOX != 0 {
        s.push_str("@group(0) @binding(2) var<storage, read_write> bb: array<atomic<i32>, 4>;\n");
    }
    for m in 0..8 {
        writeln!(s, "@group(1) @binding({m}) var t{m}: texture_2d<f32>;\n@group(1) @binding({}) var s{m}: sampler;", 8 + m).unwrap();
    }
    if k[G_OUT] & O_DST != 0 {
        s.push_str("@group(1) @binding(16) var dst: texture_2d<f32>;\n");
    }
    let (nc, ng) = (nchan(k), ngen(k));
    // Sommets : position en pixels de l'EFB, profondeur, couleurs, coordonnées déjà divisées par w.
    for (name, pos) in [("VI", "@location(0) p: vec3<f32>,"), ("VO", "@builtin(position) pos: vec4<f32>,")] {
        write!(s, "struct {name} {{ {pos}").unwrap();
        for c in 0..nc {
            write!(s, " @location({}) c{c}: vec4<f32>,", 1 + c).unwrap();
        }
        for g in 0..ng {
            write!(s, " @location({}) t{g}: vec3<f32>,", 3 + g).unwrap();
        }
        s.push_str(" }\n");
    }
    s.push_str("@vertex fn vs(i: VI) -> VO {\n    var o: VO;\n    let sh = 0.0625 * u.fogf.z;\n    o.pos = vec4<f32>((i.p.x - sh) / 320.0 - 1.0, 1.0 - (i.p.y - sh) / 264.0, i.p.z, 1.0);\n");
    for c in 0..nc {
        writeln!(s, "    o.c{c} = i.c{c};").unwrap();
    }
    for g in 0..ng {
        writeln!(s, "    o.t{g} = i.t{g};").unwrap();
    }
    s.push_str("    return o;\n}\n");
    let ztex = k[G_FOG] >> 5 & 3;
    s.push_str(if dual { "struct FO { @location(0) @blend_src(0) c: vec4<f32>, @location(0) @blend_src(1) c1: vec4<f32>," } else { "struct FO { @location(0) c: vec4<f32>," });
    if ztex != 0 {
        s.push_str(" @builtin(frag_depth) z: f32,");
    }
    s.push_str(" }\n");
    if uber {
        s.push_str(include_str!("uber.wgsl"));
        s.push_str("fn fetch(m: u32, st: vec2<i32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<i32> {\n    let mode = (key.w[16].z >> (4u * m)) & 15u;\n    let lod = lodof(dx, dy, u.lodi[m].x);\n    var f = mode & 3u;\n    if f >= 2u { f = select(0u, 1u, (lod <= 0) == (f == 2u)); }\n    let l = level(lod, i32(m), mode >> 2u);\n    switch m {\n");
        let exact = k[G_LAYOUT] & L_EXACT != 0;
        for m in 0..8 {
            let lin = if exact { format!("bili2(t{m}, st, l, {m})") } else { format!("filt(t{m}, s{m}, st, l, {m})") };
            writeln!(s, "        case {m}u: {{ if f == 1u {{ return {lin}; }} return near2(t{m}, st, l, {m}); }}").unwrap();
        }
        s.push_str("        default: { return vec4<i32>(255); }\n    }\n}\n");
    }
    if k[G_DEPTH] & D_EARLY != 0 {
        s.push_str("@early_depth_test(force)\n");
    }
    s.push_str("@fragment fn fs(i: VO) -> FO {\n    var r_: FO;\n");
    for c in 0..2 {
        if c < nc {
            writeln!(s, "    let ras{c} = byte4(clamp(i.c{c}, vec4<f32>(0.0), vec4<f32>(1.0)));").unwrap();
        } else {
            writeln!(s, "    let ras{c} = vec4<i32>(0);").unwrap();
        }
    }
    for g in 0..ng {
        writeln!(s, "    let st{g} = vec2<i32>(i.t{g}.xy / i.t{g}.z);").unwrap();
    }
    if uber {
        uber_body(&mut s, k, ng);
    } else {
        spec_body(&mut s, k, ng);
    }
    if ztex != 0 {
        writeln!(s, "    z = (zt + u.refs.w + {}) & 0xFFFFFF;\n    r_.z = f32(z) / 16777216.0;", if ztex == 1 { "z" } else { "0" }).unwrap();
    }
    if uber {
        s.push_str("    let fk = key.w[17].x;\n    if (fk & 7u) != 0u { o = vec4<i32>(fogmix(o.rgb, z, (i.pos.x - 0.5) * u.fogf.z, fk & 7u, (fk & 8u) != 0u, (fk & 16u) != 0u), o.a); }\n");
    } else {
        let f = k[G_FOG];
        if f & 7 != 0 {
            writeln!(s, "    o = vec4<i32>(fogmix(o.rgb, z, (i.pos.x - 0.5) * u.fogf.z, {}u, {}, {}), o.a);", f & 7, f >> 3 & 1 != 0, f >> 4 & 1 != 0).unwrap();
        }
    }
    finish(&mut s, k);
    s.push_str("    return r_;\n}\n");
    s
}

fn uber_body(s: &mut String, k: &Key, ng: usize) {
    s.push_str("    r = u.regs;\n    var co: array<vec2<i32>, 8>;\n");
    for g in 0..ng {
        writeln!(s, "    co[{g}] = st{g};").unwrap();
    }
    s.push_str(
        r#"    let g = key.w[16];
    let n = g.x & 31u;
    let nind = (g.x >> 13u) & 7u;
    let anyind = ((g.x >> 16u) & 1u) != 0u;
    var ind: array<vec4<i32>, 4>;
    if anyind {
        for (var q = 0u; q < 4u; q++) {
            if q < nind {
                let e = (g.y >> (6u * q)) & 63u;
                let sc = u32(select(u.iscale.x, u.iscale.y, q >= 2u)) >> (8u * (q & 1u));
                let c = co[e >> 3u] >> vec2<u32>(sc & 15u, (sc >> 4u) & 15u);
                ind[q] = fetch(e & 7u, c, dpdxCoarse(vec2<f32>(c)), dpdyCoarse(vec2<f32>(c)));
            }
        }
    }
    var ps = vec2<i32>(0);
    var l = vec4<i32>(255);
    for (var q = 0u; q < 16u; q++) {
        if q >= n { break; }
        let w = key.w[q];
        let b = co[(w.z >> 17u) & 7u];
        var c = b;
        var bump = 0;
        let x = w.w & 0x1FFFFFu;
        if anyind && x != 0u {
            let raw = ind[x & 3u].abg;
            let fmt = (x >> 2u) & 3u;
            let bits = select(6u - fmt, 8u, fmt == 0u);
            var v = raw & vec3<i32>((1 << bits) - 1);
            let bv = select(1, -128, fmt == 0u);
            v += select(vec3<i32>(0), vec3<i32>(bv), vec3<bool>((x & 16u) != 0u, (x & 32u) != 0u, (x & 64u) != 0u));
            let bsel = (x >> 7u) & 3u;
            if bsel != 0u { bump = raw[bsel - 1u] & select(select(0xF8, 0xE0, fmt == 1u), 0xF0, fmt == 2u); }
            var o = vec2<i32>(0);
            let mid = (x >> 9u) & 15u;
            if (mid & 3u) != 0u { o = warp(b, v, mid); }
            c = vec2<i32>(wrapf(b.x, (x >> 13u) & 7u), wrapf(b.y, (x >> 16u) & 7u)) + o;
            if ((x >> 20u) & 1u) != 0u { c += ps; }
        }
        ps = c;
        l = vec4<i32>(255);
        if ((w.z >> 13u) & 1u) != 0u { l = fetch((w.z >> 14u) & 7u, c, dpdxCoarse(vec2<f32>(c)), dpdyCoarse(vec2<f32>(c))); }
        tev(w, l, bump, ras0, ras1);
    }
    let last = key.w[n - 1u];
    var o = vec4<i32>(r[(last.x >> 22u) & 3u].rgb, r[(last.y >> 22u) & 3u].a) & vec4<i32>(255);
"#,
    );
    if k[G_TEV] & 1 == 0 {
        s.push_str(
            r#"    let t0 = atest((g.x >> 5u) & 7u, o.a, u.refs.x);
    let t1 = atest((g.x >> 8u) & 7u, o.a, u.refs.y);
    var ok: bool;
    switch (g.x >> 11u) & 3u {
        case 0u: { ok = t0 && t1; }
        case 1u: { ok = t0 || t1; }
        case 2u: { ok = t0 != t1; }
        default: { ok = t0 == t1; }
    }
    if !ok { discard; }
"#,
        );
    }
    s.push_str("    var z = clamp(i32(i.pos.z * 16777216.0), 0, 0xFFFFFF);\n");
    if k[G_FOG] >> 5 & 3 != 0 {
        s.push_str("    let zk = (key.w[17].x >> 7u) & 3u;\n    var zt = (l.r << 16u) | (l.g << 8u) | l.b;\n    if zk == 0u { zt = l.a; } else if zk == 1u { zt = (l.a << 8u) | l.r; }\n");
    }
}

fn spec_body(s: &mut String, k: &Key, ng: usize) {
    let n = stages(k);
    let any = k[G_TEV] >> 16 & 1 != 0;
    let nind = (k[G_TEV] >> 13 & 7).min(4) as usize;
    let st = |c: usize| if ng == 0 { "vec2<i32>(0)".to_string() } else { format!("st{c}") };
    for q in 0..4 {
        writeln!(s, "    var r{q} = u.regs[{q}];").unwrap();
    }
    if any {
        for q in 0..4usize {
            let used = q < nind && (0..n).any(|i| k[4 * i + 3] & 0x1F_FFFF != 0 && k[4 * i + 3] as usize & 3 == q);
            if !used {
                writeln!(s, "    let ind{q} = vec4<i32>(0);").unwrap();
                continue;
            }
            let e = k[G_IREF] >> (6 * q) & 63;
            writeln!(s, "    let sc{q} = u32(u.iscale.{}) >> {}u;\n    let ic{q} = {} >> vec2<u32>(sc{q} & 15u, (sc{q} >> 4u) & 15u);", if q < 2 { "x" } else { "y" }, 8 * (q & 1), st((e >> 3) as usize)).unwrap();
            let t = sample(s, k, (e & 7) as usize, &format!("ic{q}"));
            writeln!(s, "    let ind{q} = {t};").unwrap();
        }
        s.push_str("    var ps = vec2<i32>(0);\n");
    }
    for i in 0..n {
        let w = &k[4 * i..4 * i + 4];
        let (ce, ae, src, x) = (w[0], w[1], w[2], w[3] & 0x1F_FFFF);
        let base = st((src >> 17 & 7) as usize);
        let has_ind = any && x != 0;
        let coord = if has_ind {
            let fmt = x >> 2 & 3;
            let bits = [8, 5, 4, 3][fmt as usize];
            writeln!(s, "    let raw{i} = ind{}.abg;\n    var iv{i} = raw{i} & vec3<i32>({});", x & 3, (1 << bits) - 1).unwrap();
            let bv = if fmt == 0 { -128 } else { 1 };
            if x >> 4 & 7 != 0 {
                let b = |j: u32| if x >> (4 + j) & 1 != 0 { bv } else { 0 };
                writeln!(s, "    iv{i} += vec3<i32>({}, {}, {});", b(0), b(1), b(2)).unwrap();
            }
            let bsel = x >> 7 & 3;
            if bsel != 0 {
                writeln!(s, "    let bump{i} = raw{i}[{}] & {};", bsel - 1, [0xF8, 0xE0, 0xF0, 0xF8][fmt as usize]).unwrap();
            } else {
                writeln!(s, "    let bump{i} = 0;").unwrap();
            }
            let wr = |v: &str, w: u32| match w {
                0 => v.to_string(),
                1..=5 => format!("({v} & {})", (32768 >> (w - 1)) - 1),
                _ => "0".into(),
            };
            let mid = x >> 9 & 15;
            let mut e = format!("vec2<i32>({}, {})", wr(&format!("{base}.x"), x >> 13 & 7), wr(&format!("{base}.y"), x >> 16 & 7));
            if mid & 3 != 0 {
                e += &format!(" + warp({base}, iv{i}, {mid}u)");
            }
            if x >> 20 & 1 != 0 {
                e += " + ps";
            }
            writeln!(s, "    let tc{i} = {e};").unwrap();
            format!("tc{i}")
        } else {
            base
        };
        if any {
            writeln!(s, "    ps = {coord};").unwrap();
        }
        match stage_map(k, i) {
            Some(m) => {
                let t = sample(s, k, m, &coord);
                writeln!(s, "    let tx_{i} = {t};").unwrap();
            }
            None => writeln!(s, "    let tx_{i} = vec4<i32>(255);").unwrap(),
        }
        let tex = format!("tex{i}");
        writeln!(s, "    let {tex} = {};", swizzle(&format!("tx_{i}"), w[3] >> 21)).unwrap();
        let ras = format!("ra{i}");
        let chan = src & 7;
        let rv = match chan {
            0 | 1 => swizzle(&format!("ras{chan}"), src >> 20),
            5 if has_ind => format!("vec4<i32>(bump{i})"),
            6 if has_ind => format!("vec4<i32>(bump{i} | (bump{i} >> 5u))"),
            _ => "vec4<i32>(0)".into(),
        };
        writeln!(s, "    let {ras} = {rv};").unwrap();
        let frac = |v: u32| [255, 223, 191, 159, 128, 96, 64, 32][v as usize & 7];
        let (sk, sa) = (src >> 3 & 31, src >> 8 & 31);
        let cc = ["x", "y", "z", "w"];
        let kc = match sk {
            0..=7 => format!("vec3<i32>({})", frac(sk)),
            12..=15 => format!("u.konst[{}].rgb", sk - 12),
            16.. => format!("vec3<i32>(u.konst[{}].{})", sk & 3, cc[(sk as usize - 16) >> 2]),
            _ => "vec3<i32>(0)".into(),
        };
        let ka = match sa {
            0..=7 => format!("{}", frac(sa)),
            16.. => format!("u.konst[{}].{}", sa & 3, cc[(sa as usize - 16) >> 2]),
            _ => "0".into(),
        };
        let cin = |x: u32| match x {
            0 | 2 | 4 | 6 => format!("r{}.rgb", x / 2),
            1 | 3 | 5 | 7 => format!("r{}.aaa", x / 2),
            8 => format!("{tex}.rgb"),
            9 => format!("{tex}.aaa"),
            10 => format!("{ras}.rgb"),
            11 => format!("{ras}.aaa"),
            12 => "vec3<i32>(255)".into(),
            13 => "vec3<i32>(128)".into(),
            14 => kc.clone(),
            _ => "vec3<i32>(0)".into(),
        };
        let ain = |x: u32| match x {
            0..=3 => format!("r{x}.a"),
            4 => format!("{tex}.a"),
            5 => format!("{ras}.a"),
            6 => ka.clone(),
            _ => "0".into(),
        };
        // a, b et c sur 8 bits (déjà le cas sauf pour les registres).
        let c8 = |x: u32| if x < 8 { format!("({} & vec3<i32>(255))", cin(x)) } else { cin(x) };
        let a8 = |x: u32| if x < 4 { format!("({} & 255)", ain(x)) } else { ain(x) };
        let cs = [ce >> 12 & 15, ce >> 8 & 15, ce >> 4 & 15, ce & 15];
        let als = [ae >> 13 & 7, ae >> 10 & 7, ae >> 7 & 7, ae >> 4 & 7];
        let name = |s: &mut String, v: String, n: &str, ty: &str| -> String {
            if v == "vec3<i32>(0)" || v == "0" {
                return v;
            }
            writeln!(s, "    var {n}{i}: {ty} = {v};").unwrap();
            format!("{n}{i}")
        };
        let v3 = "vec3<i32>";
        let ca = [name(s, c8(cs[0]), "ca", v3), name(s, c8(cs[1]), "cb", v3), name(s, c8(cs[2]), "cc", v3), cin(cs[3])];
        let aa = [name(s, a8(als[0]), "aa", "i32"), name(s, a8(als[1]), "ab", "i32"), name(s, a8(als[2]), "ac", "i32"), ain(als[3])];
        let wide = |m: u32, v: &str| match m {
            0 => format!("{v}.r"),
            1 => format!("(({v}.g << 8u) | {v}.r)"),
            _ => format!("(({v}.b << 16u) | ({v}.g << 8u) | {v}.r)"),
        };
        let op = |e: u32| if e >> 18 & 1 != 0 { "==" } else { ">" };
        let vc = if ce >> 16 & 3 == 3 {
            let m = ce >> 20 & 3;
            let (x, y) = if m == 3 { (ca[0].clone(), ca[1].clone()) } else { (wide(m, &ca[0]), wide(m, &ca[1])) };
            format!("{} + select(vec3<i32>(0), {}, {x} {} {y})", ca[3], ca[2], op(ce))
        } else {
            combine(ce, 3, &ca[0], &ca[1], &ca[2], &ca[3])
        };
        let va = if ae >> 16 & 3 == 3 {
            let m = ae >> 20 & 3;
            let (x, y) = if m == 3 { (aa[0].clone(), aa[1].clone()) } else { (wide(m, &ca[0]), wide(m, &ca[1])) };
            format!("{} + select(0, {}, {x} {} {y})", aa[3], aa[2], op(ae))
        } else {
            combine(ae, 1, &aa[0], &aa[1], &aa[2], &aa[3])
        };
        writeln!(s, "    let vc{i} = {};\n    let va{i} = {};", clamp(ce, 3, &vc), clamp(ae, 1, &va)).unwrap();
        let (cd, ad) = (ce >> 22 & 3, ae >> 22 & 3);
        writeln!(s, "    r{cd} = vec4<i32>(vc{i}, r{cd}.a);\n    r{ad}.a = va{i};").unwrap();
    }
    let (lc, la) = (k[4 * (n - 1)], k[4 * (n - 1) + 1]);
    writeln!(s, "    var o = vec4<i32>(r{}.rgb, r{}.a) & vec4<i32>(255);", lc >> 22 & 3, la >> 22 & 3).unwrap();
    if !alpha_always(k) {
        let w = k[G_TEV];
        let t = |f: u32, c: &str| match f {
            0 => "false".to_string(),
            7 => "true".into(),
            _ => format!("(o.a {} u.refs.{c})", ["", "<", "==", "<=", ">", "!=", ">="][f as usize]),
        };
        let (p, q) = (t(w >> 5 & 7, "x"), t(w >> 8 & 7, "y"));
        writeln!(s, "    if !({p} {} {q}) {{ discard; }}", ["&&", "||", "!=", "=="][(w >> 11 & 3) as usize]).unwrap();
    }
    s.push_str("    var z = clamp(i32(i.pos.z * 16777216.0), 0, 0xFFFFFF);\n");
    let f = k[G_FOG];
    if f >> 5 & 3 != 0 {
        let l = format!("tx_{}", n - 1);
        let v = match f >> 7 & 3 {
            0 => format!("{l}.a"),
            1 => format!("({l}.a << 8u) | {l}.r"),
            _ => format!("({l}.r << 16u) | ({l}.g << 8u) | {l}.b"),
        };
        writeln!(s, "    let zt = {v};").unwrap();
    }
}
