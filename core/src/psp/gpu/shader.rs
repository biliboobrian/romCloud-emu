//! Programmes du dessin : un par réglage (mots `M0`, `M1` constants), et un général qui lit ces mots dans
//! le bloc d'uniformes. Les calculs de couleur sont ceux de `raster` en entiers.

/// Réglage complet d'un dessin : programme (m0, m1) et état fixe (f0, f1).
pub type Key = [u32; 4];

// --- m0 ---
pub const TEX_CPU: u32 = 1;
pub const TEX_FB: u32 = 2;
pub const LINEAR: u32 = 1 << 2;
pub const MIPBLEND: u32 = 1 << 3;
pub const FUNC_SHIFT: u32 = 4;
pub const TEXA: u32 = 1 << 7;
pub const DBL: u32 = 1 << 8;
pub const FOG: u32 = 1 << 9;
pub const ATEST: u32 = 1 << 10;
pub const AFUNC_SHIFT: u32 = 11;
pub const CTEST: u32 = 1 << 14;
pub const CFUNC_SHIFT: u32 = 15;
pub const FMT_SHIFT: u32 = 17;
pub const DITHER: u32 = 1 << 19;
pub const CLEAR: u32 = 1 << 20;
pub const CLAMP_U: u32 = 1 << 21;
pub const CLAMP_V: u32 = 1 << 22;
/// Sortie : 0 couleur, 1 zéro, 2 blanc, 3 couleur inversée.
pub const OUT_SHIFT: u32 = 23;
/// Programme général : les mots viennent des uniformes.
pub const UBER: u32 = 1 << 31;

// --- m1 ---
/// Source : 0 telle quelle, 1 multipliée ici par son facteur, 2 facteur du matériel (dépend de l'image).
pub const BS_PRE: u32 = 1;
pub const BS_HW: u32 = 2;
/// Facteur de la source (BS_PRE) : 0 alpha, 1 1 - alpha, 2 2·alpha, 3 1 - 2·alpha, 4 constante A.
pub const SFV_SHIFT: u32 = 2;
/// Facteur de l'image : 0 aucun, 1 couleur, 2 1 - couleur, 3 alpha, 4 1 - alpha, 5 2·alpha, 6 1 - 2·alpha, 7 constante B.
pub const DFV_SHIFT: u32 = 5;
/// Correction d'arrondi : 1 addition, 2 soustractions.
pub const OFFK_SHIFT: u32 = 8;
/// Sans deuxième sortie : facteur de l'image (scalaire) dans l'alpha de sortie.
pub const DF_ALPHA: u32 = 1 << 10;
/// Alpha de sortie = valeur du stencil (uniforme).
pub const AOUT: u32 = 1 << 11;
/// Couleur ramenée aux bits du format de l'image.
pub const QUANT: u32 = 1 << 12;

// --- f0 ---
/// Mélange : 0 aucun, 1 addition, 2 source - image, 3 image - source, 4 minimum, 5 maximum.
pub const F_OP_SHIFT: u32 = 0;
/// Facteur source : 0 un, 1 image, 2 1 - image, 3 alpha de l'image, 4 1 - alpha de l'image.
pub const F_SRC_SHIFT: u32 = 3;
/// Facteur image : 0 zéro, 1 deuxième sortie, 2 alpha de sortie, 3 constante, 4 alpha de l'image, 5 1 - alpha de l'image, 6 un.
pub const F_DST_SHIFT: u32 = 6;
/// Alpha : 0 non écrit, 1 remplacé, 2 inversé, 3 ajouté, 4 retranché.
pub const F_ALPHA_SHIFT: u32 = 9;
pub const F_MASK_SHIFT: u32 = 12;
pub const F_ZFUNC_SHIFT: u32 = 16;
pub const F_ZWRITE: u32 = 1 << 19;
pub const F_STENCIL: u32 = 1 << 20;
pub const F_SFUNC_SHIFT: u32 = 21;
pub const F_SFAIL_SHIFT: u32 = 24;
pub const F_ZFAIL_SHIFT: u32 = 27;
// --- f1 --- : bits 0-2 opération si réussite, 8-15 masque de lecture, 16-23 masque d'écriture.

/// Taille du bloc d'uniformes.
pub const UNI: usize = 160;

const BODY: &str = r#"
struct U {
    size: vec4<f32>,
    zr: vec4<f32>,
    mode: vec4<u32>,
    test: vec4<u32>,
    cols: vec4<u32>,
    ftex: vec4<f32>,
    dith: array<vec4<i32>, 4>,
}
@group(0) @binding(0) var<uniform> u: U;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var smp: sampler;

struct VI {
    @location(0) pos: vec3<f32>,
    @location(1) tq: vec3<f32>,
    @location(2) col: vec4<f32>,
    @location(3) spec: vec4<f32>,
    @location(4) fl: vec2<f32>,
}
struct VO {
    @builtin(position) p: vec4<f32>,
    @location(0) z: f32,
    @location(1) tq: vec3<f32>,
    @location(2) col: vec4<f32>,
    @location(3) spec: vec3<f32>,
    @location(4) fog: f32,
    @location(5) @interpolate(flat) lod: f32,
}

@vertex
fn vs(i: VI) -> VO {
    var o: VO;
    o.p = vec4<f32>(i.pos.x * u.size.x - 1.0, 1.0 - i.pos.y * u.size.y, 0.5, 1.0);
    o.z = i.pos.z;
    o.tq = i.tq;
    o.col = i.col;
    o.spec = i.spec.xyz;
    o.fog = i.fl.x;
    o.lod = i.fl.y;
    return o;
}

fn ch3(c: u32) -> vec3<u32> {
    return vec3<u32>(c & 255u, (c >> 8u) & 255u, (c >> 16u) & 255u);
}
fn to8(c: vec4<f32>) -> vec4<u32> {
    return vec4<u32>(c * 255.0 + 0.5);
}
fn wrapc(x: i32, m: i32, cl: bool) -> i32 {
    if cl { return clamp(x, 0, m); }
    return x & m;
}
// Texel d'une texture décodée : au plus proche comme le dessin logiciel, bilinéaire par le matériel.
fn fetch(uv: vec2<f32>, level: i32) -> vec4<u32> {
    let d0 = vec2<f32>(textureDimensions(tex, 0));
    let lv = clamp(level, 0, i32(textureNumLevels(tex)) - 1);
    if (M0 & 4u) != 0u {
        return to8(textureSampleLevel(tex, smp, uv / d0, f32(lv)));
    }
    let d = vec2<i32>(textureDimensions(tex, lv));
    let s = uv * (vec2<f32>(d) / d0);
    let x = wrapc(i32(floor(s.x)), d.x - 1, (M0 & 0x200000u) != 0u);
    let y = wrapc(i32(floor(s.y)), d.y - 1, (M0 & 0x400000u) != 0u);
    return to8(textureLoad(tex, vec2<i32>(x, y), lv));
}
// Texel d'une image dessinée (restée ici) : coordonnées en pixels de la console, image k fois plus fine.
fn fetch_fb(uv: vec2<f32>) -> vec4<u32> {
    let ts = u.ftex.zw;
    let e = 0.5 / u.size.z;
    var p = uv;
    if (M0 & 0x200000u) != 0u { p.x = clamp(p.x, 0.0, ts.x - e); } else { p.x = p.x - floor(p.x / ts.x) * ts.x; }
    if (M0 & 0x400000u) != 0u { p.y = clamp(p.y, 0.0, ts.y - e); } else { p.y = p.y - floor(p.y / ts.y) * ts.y; }
    let q = (p + u.ftex.xy) * u.size.z;
    let dims = vec2<f32>(textureDimensions(tex, 0));
    if (M0 & 4u) != 0u {
        return to8(textureSampleLevel(tex, smp, q / dims, 0.0));
    }
    return to8(textureLoad(tex, clamp(vec2<i32>(floor(q)), vec2<i32>(0), vec2<i32>(dims) - 1), 0));
}
fn dmin(v: vec3<u32>, d: u32) -> vec3<u32> {
    return min(v << vec3<u32>(d), vec3<u32>(255u));
}
fn texfunc(p: vec4<u32>, t: vec4<u32>) -> vec4<u32> {
    let d = (M0 >> 8u) & 1u;
    let ta = (M0 & 0x80u) != 0u;
    let func = (M0 >> 4u) & 7u;
    var ma = p.a;
    if ta { ma = ((p.a + 1u) * t.a) >> 8u; }
    var rgb: vec3<u32>;
    var a = ma;
    if func == 0u {
        rgb = min((((p.rgb + 1u) * t.rgb) << vec3<u32>(d)) >> vec3<u32>(8u), vec3<u32>(255u));
    } else if func == 1u {
        if ta {
            rgb = min((((p.rgb + 1u) * (255u - t.a) + (t.rgb + 1u) * t.a) << vec3<u32>(d)) >> vec3<u32>(8u), vec3<u32>(255u));
        } else {
            rgb = dmin(t.rgb, d);
        }
        a = p.a;
    } else if func == 2u {
        rgb = min((((255u - t.rgb) * p.rgb + t.rgb * ch3(u.cols.y) + 255u) << vec3<u32>(d)) >> vec3<u32>(8u), vec3<u32>(255u));
    } else if func == 3u {
        rgb = dmin(t.rgb, d);
        if ta { a = t.a; } else { a = p.a; }
    } else {
        rgb = dmin(p.rgb + t.rgb, d);
    }
    return vec4<u32>(rgb, a);
}
fn cmp(f: u32, a: u32, b: u32) -> bool {
    switch f {
        case 0u { return false; }
        case 1u { return true; }
        case 2u { return a == b; }
        case 3u { return a != b; }
        case 4u { return a < b; }
        case 5u { return a <= b; }
        case 6u { return a > b; }
        default { return a >= b; }
    }
}
// Couleur ramenée aux bits du format (comme écrite puis relue).
fn quant3(c: vec3<u32>, fmt: u32) -> vec3<u32> {
    if fmt == 0u {
        return vec3<u32>((c.r & 0xF8u) | (c.r >> 5u), (c.g & 0xFCu) | (c.g >> 6u), (c.b & 0xF8u) | (c.b >> 5u));
    }
    if fmt == 1u { return (c & vec3<u32>(0xF8u)) | (c >> vec3<u32>(5u)); }
    if fmt == 2u { return (c >> vec3<u32>(4u)) * 17u; }
    return c;
}
fn quanta(a: u32, fmt: u32) -> u32 {
    if fmt == 0u { return 255u; }
    if fmt == 1u { return (a >> 7u) * 255u; }
    if fmt == 2u { return (a >> 4u) * 17u; }
    return a;
}
// Produit du mélange : ((2c + 1)(2f + 1)) / 1024.
fn mulb(c: vec3<u32>, f: vec3<u32>) -> vec3<u32> {
    return ((c * 2u + 1u) * (f * 2u + 1u)) >> vec3<u32>(10u);
}

@fragment
fn fs(i: VO) -> FO {
    var o: FO;
    let zi = clamp(floor(i.z + 0.03125), 0.0, 65535.0);
    if zi < u.zr.x || zi > u.zr.y { discard; }
    o.z = zi / 65535.0;
    let fmt = (M0 >> 17u) & 3u;
    var c = vec4<u32>(clamp(i.col, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0 + 0.5);
    if (M0 & 0x100000u) != 0u {
        o.c = vec4<f32>(vec4<u32>(quant3(c.rgb, fmt), quanta(c.a, fmt))) / 255.0;
        SECOND0
        return o;
    }
    let tm = M0 & 3u;
    if tm != 0u {
        let uv = i.tq.xy / i.tq.z;
        var t: vec4<u32>;
        if tm == 2u {
            t = fetch_fb(uv);
        } else {
            let lv = i32(i.lod);
            t = fetch(uv, lv);
            if (M0 & 8u) != 0u {
                let lf = u32(fract(i.lod) * 16.0 + 0.5);
                if lf != 0u {
                    let t2 = fetch(uv, lv + 1);
                    t = (t * (16u - lf) + t2 * lf) >> vec4<u32>(4u);
                }
            }
        }
        c = texfunc(c, t);
    }
    let sp = vec3<u32>(clamp(i.spec, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5);
    c = vec4<u32>(min(c.rgb + sp, vec3<u32>(255u)), c.a);
    if (M0 & 0x200u) != 0u {
        let f = u32(clamp(i.fog * 255.0, 0.0, 255.0));
        c = vec4<u32>((c.rgb * f + ch3(u.cols.x) * (255u - f) + 127u) / 255u, c.a);
    }
    if (M0 & 0x4000u) != 0u {
        let v = (c.r | (c.g << 8u) | (c.b << 16u)) & u.test.w;
        let cf = (M0 >> 15u) & 3u;
        if cf == 0u || (cf == 2u && v != u.test.z) || (cf == 3u && v == u.test.z) { discard; }
    }
    if (M0 & 0x400u) != 0u {
        if !cmp((M0 >> 11u) & 7u, c.a & u.test.y, u.test.x) { discard; }
    }
    var s = c.rgb;
    if (M0 & 0x80000u) != 0u {
        let p = vec2<i32>(i.p.xy / u.size.z);
        let d = u.dith[p.y & 3][p.x & 3];
        s = vec3<u32>(clamp(vec3<i32>(s) + d, vec3<i32>(0), vec3<i32>(255)));
    }
    let om = (M0 >> 23u) & 3u;
    if om == 1u { s = vec3<u32>(0u); }
    if om == 2u { s = vec3<u32>(255u); }
    if om == 3u { s = 255u - quant3(s, fmt); }
    if (M1 & 0x1000u) != 0u { s = quant3(s, fmt); }
    // Facteur de l'image.
    let dfv = (M1 >> 5u) & 7u;
    var fd = vec3<u32>(0u);
    let a2 = min(2u * c.a, 255u);
    switch dfv {
        case 1u { fd = s; }
        case 2u { fd = 255u - s; }
        case 3u { fd = vec3<u32>(c.a); }
        case 4u { fd = vec3<u32>(255u - c.a); }
        case 5u { fd = vec3<u32>(a2); }
        case 6u { fd = vec3<u32>(255u - a2); }
        case 7u { fd = ch3(u.cols.w); }
        default {}
    }
    let bs = M1 & 3u;
    var rgb: vec3<f32>;
    if bs == 1u {
        var fa: vec3<u32>;
        switch (M1 >> 2u) & 7u {
            case 0u { fa = vec3<u32>(c.a); }
            case 1u { fa = vec3<u32>(255u - c.a); }
            case 2u { fa = vec3<u32>(a2); }
            case 3u { fa = vec3<u32>(255u - a2); }
            default { fa = ch3(u.cols.z); }
        }
        var p = vec3<f32>(mulb(s, fa));
        // Arrondi du matériel (au plus proche) ramené à celui du dessin logiciel (deux troncatures).
        let offk = (M1 >> 8u) & 3u;
        let h = (vec3<f32>(fd) * 2.0 + 1.0) / 1024.0;
        if offk == 1u { p = p + h - 0.5; }
        if offk == 2u { p = p + 0.5 - h; }
        rgb = p / 255.0;
    } else if bs == 2u {
        rgb = (vec3<f32>(s) * 2.0 + 1.0) / 512.0;
    } else {
        rgb = vec3<f32>(s) / 255.0;
    }
    var alpha = f32(c.a) / 255.0;
    if (M1 & 0x800u) != 0u { alpha = u.zr.z; }
    if (M1 & 0x400u) != 0u { alpha = (f32(fd.x) * 2.0 + 1.0) / 512.0; }
    o.c = vec4<f32>(rgb, alpha);
    SECOND1
    return o;
}
"#;

/// Source WGSL du réglage `k` ; `dual` : deuxième sortie de mélange.
pub fn wgsl(k: &Key, dual: bool) -> String {
    let mut s = String::new();
    if dual {
        s.push_str("enable dual_source_blending;\n");
        s.push_str("struct FO { @location(0) @blend_src(0) c: vec4<f32>, @location(0) @blend_src(1) c1: vec4<f32>, @builtin(frag_depth) z: f32 }\n");
    } else {
        s.push_str("struct FO { @location(0) c: vec4<f32>, @builtin(frag_depth) z: f32 }\n");
    }
    let body = BODY
        .replace("SECOND0", if dual { "o.c1 = vec4<f32>(0.0);" } else { "" })
        .replace("SECOND1", if dual { "o.c1 = vec4<f32>((vec3<f32>(fd) * 2.0 + 1.0) / 512.0, 0.0);" } else { "" });
    if k[0] & UBER != 0 {
        s.push_str(&body.replace("M0", "u.mode.x").replace("M1", "u.mode.y"));
    } else {
        s.push_str(&format!("const M0: u32 = {}u;\nconst M1: u32 = {}u;\n", k[0], k[1]));
        s.push_str(&body);
    }
    s
}

/// Réglage du programme général pour le même état fixe.
pub fn uber_of(k: &Key) -> Key {
    [UBER, 0, k[2], k[3]]
}

/// Copies et synchronisations : envoi de la mémoire, alpha ↔ stencil.
pub const UTIL: &str = r#"
struct P { a: vec4<f32> }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var srcu: texture_2d<u32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.5, 1.0);
}
// a = k, bit, valeur d'alpha, 0.
@fragment
fn up_color(@builtin(position) q: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src, vec2<i32>(q.xy / p.a.x), 0);
}
struct D { @builtin(frag_depth) z: f32 }
@fragment
fn up_depth(@builtin(position) q: vec4<f32>) -> D {
    var o: D;
    o.z = f32(textureLoad(srcu, vec2<i32>(q.xy / p.a.x), 0).r) / 65535.0;
    return o;
}
// Bit du stencil mis là où l'alpha de l'image l'a.
@fragment
fn a2s(@builtin(position) q: vec4<f32>) {
    let a = u32(textureLoad(src, vec2<i32>(q.xy), 0).a * 255.0 + 0.5);
    if (a & u32(p.a.y)) == 0u { discard; }
}
@fragment
fn s2a(@builtin(position) q: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, p.a.z);
}
"#;

/// Relectures et affichage (image rangée dans le tampon de `gpu_view`).
pub const CALC: &str = r#"
struct P { a: vec4<u32>, b: vec4<u32> }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var ta: texture_2d<f32>;
@group(0) @binding(2) var dep: texture_depth_2d;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;

// a = x0, y0, largeur, hauteur (pixels de la console) ; b = k, profondeur ?.
@compute @workgroup_size(8, 8)
fn read(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= p.a.z || g.y >= p.a.w { return; }
    let q = (p.a.xy + g.xy) * p.b.x + p.b.x / 2u;
    let i = g.y * p.a.z + g.x;
    if p.b.y != 0u {
        let d = textureDimensions(dep);
        if q.x >= d.x || q.y >= d.y { out[i] = 0u; return; }
        out[i] = u32(textureLoad(dep, q, 0) * 65535.0 + 0.5);
    } else {
        let d = textureDimensions(ta);
        if q.x >= d.x || q.y >= d.y { out[i] = 0u; return; }
        out[i] = pack4x8unorm(textureLoad(ta, q, 0));
    }
}
// a = largeur, hauteur de l'image montrée (pixels fins).
@compute @workgroup_size(8, 8)
fn show(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= p.a.x || g.y >= p.a.y { return; }
    let d = textureDimensions(ta);
    var v = 0u;
    if g.x < d.x && g.y < d.y { v = pack4x8unorm(textureLoad(ta, g.xy, 0)); }
    out[g.y * p.a.x + g.x] = v | 0xFF000000u;
}
"#;
