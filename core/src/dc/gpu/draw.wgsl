// PowerVR2 sur le processeur graphique : sommets, couleur d'un pixel, listes par pixel.
//
// Position : w = 1, attributs multipliés d'avance par 1/w (la « profondeur » de la puce), interpolés
// linéairement à l'écran et divisés ici, comme le dessinateur logiciel. Couleurs de 0 à 255, arrondies aux
// mêmes endroits que lui.

struct Frame {
    size: vec2<f32>,
    zscale: f32,
    k: u32,
    width: u32,
    max_nodes: u32,
    pt_ref: u32,
    shad: u32,
    clamp_max: u32,
    clamp_min: u32,
    fog_ram: u32,
    fog_vert: u32,
    fog_density: f32,
    bd: f32,
    tile: u32,
    pad1: u32,
    fog: array<vec4<u32>, 32>,
    // Plans du fond : w, puis par volume u, v, couleur (3), couleur ajoutée (3).
    bg: array<vec4<f32>, 17>,
    // Tuiles (64 par ligne) où vont des transparents sensibles aux volumes.
    mask: array<vec4<u32>, 32>,
}
@group(0) @binding(0) var<uniform> f: Frame;
@group(0) @binding(1) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> nodes: array<vec4<u32>>;
@group(1) @binding(0) var t0: texture_2d<f32>;
@group(1) @binding(1) var s0: sampler;
@group(1) @binding(2) var t1: texture_2d<f32>;
@group(1) @binding(3) var s1: sampler;

// Volume dessiné (objets sensibles aux volumes), fond, texel assez opaque exigé.
override VOL: u32 = 0u;
override BG: bool = false;
override PT: bool = false;

const F_TEX0 = 1u;
const F_TEX1 = 2u;
const F_OFF = 4u;
const F_BUMP0 = 8u;
const F_BUMP1 = 16u;
const F_TWO = 32u;
const F_PAIR = 64u;
const F_PT = 128u;
const F_ZERO = 256u;
const F_SHADOW = 512u;
const F_SKIP = 1024u;

struct VIn {
    @location(0) p: vec3<f32>,
    @location(1) uv0: vec2<f32>,
    @location(2) c0: vec4<f32>,
    @location(3) o0: vec4<f32>,
    @location(4) uv1: vec2<f32>,
    @location(5) c1: vec4<f32>,
    @location(6) o1: vec4<f32>,
    // TSP des deux volumes, drapeaux, numéro de la primitive.
    @location(7) d: vec4<u32>,
    // Listes : premier élément, coin, taille (0 : compteur de la tuile).
    @location(8) r: vec3<u32>,
}

fn place(p: vec3<f32>) -> vec4<f32> {
    let q = p.xy / f.size * 2.0 - 1.0;
    return vec4<f32>(q.x, -q.y, p.z * f.zscale, 1.0);
}

struct One {
    @invariant @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(linear) a: vec3<f32>,
    @location(1) @interpolate(linear) c: vec4<f32>,
    @location(2) @interpolate(linear) o: vec4<f32>,
    @location(3) @interpolate(flat) d: vec4<u32>,
}

// Un seul volume.
@vertex
fn vs(v: VIn) -> One {
    var r: One;
    r.pos = place(v.p);
    let k = VOL == 1u && (v.d.z & F_TWO) != 0u;
    r.a = vec3<f32>(select(v.uv0, v.uv1, k) * v.p.z, v.p.z);
    r.c = select(v.c0, v.c1, k).zyxw * 255.0 * v.p.z;
    r.o = select(v.o0, v.o1, k).zyxw * 255.0 * v.p.z;
    r.d = v.d;
    if k {
        r.d.x = v.d.y;
    }
    return r;
}

struct Two {
    @invariant @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(linear) a: vec3<f32>,
    @location(1) @interpolate(linear) c: vec4<f32>,
    @location(2) @interpolate(linear) o: vec4<f32>,
    @location(3) @interpolate(flat) d: vec4<u32>,
    @location(4) @interpolate(linear) a1: vec2<f32>,
    @location(5) @interpolate(linear) c1: vec4<f32>,
    @location(6) @interpolate(linear) o1: vec4<f32>,
    @location(7) @interpolate(flat) r: vec3<u32>,
}

@vertex
fn vs_list(v: VIn) -> Two {
    var r: Two;
    r.pos = place(v.p);
    r.a = vec3<f32>(v.uv0 * v.p.z, v.p.z);
    r.c = v.c0.zyxw * 255.0 * v.p.z;
    r.o = v.o0.zyxw * 255.0 * v.p.z;
    r.d = v.d;
    r.a1 = v.uv1 * v.p.z;
    r.c1 = v.c1.zyxw * 255.0 * v.p.z;
    r.o1 = v.o1.zyxw * 255.0 * v.p.z;
    r.r = v.r;
    return r;
}

struct Pos {
    @invariant @builtin(position) pos: vec4<f32>,
}
@vertex
fn vs_pos(@location(0) p: vec3<f32>) -> Pos {
    return Pos(place(p));
}

// Pixels dont seule la profondeur (ou le marquage) compte.
@fragment
fn fs_none() {}

fn ch(v: u32) -> vec4<f32> {
    return vec4<f32>(f32((v >> 16u) & 255u), f32((v >> 8u) & 255u), f32(v & 255u), f32(v >> 24u));
}
fn mulr(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return floor(a * b * (1.0 / 255.0) + 0.5);
}

fn fog_level(w: f32) -> f32 {
    let v = clamp(w * f.fog_density, 1.0, 255.9999);
    let b = bitcast<u32>(v);
    let e = (b >> 23u) - 127u;
    let m = (b >> 19u) & 15u;
    let x = (b >> 11u) & 255u;
    let i = min(e * 16u + m, 127u);
    let t = f.fog[i >> 2u][i & 3u];
    return f32((((t >> 8u) & 255u) * (255u - x) + (t & 255u) * x) / 255u);
}

fn fogged(c: vec4<f32>, col: u32, k: f32) -> vec4<f32> {
    return vec4<f32>(mulr(c.rgb, vec3<f32>(255.0 - k)) + mulr(ch(col).rgb, vec3<f32>(k)), c.a);
}

fn rounded(c: vec4<f32>, inv: f32) -> vec4<f32> {
    return floor(clamp(c * inv + 0.5, vec4<f32>(0.0), vec4<f32>(255.0)));
}

// Niveau de la texture : pas par pixel (le plus grand des deux axes), pondéré par le réglage D.
fn level(flags: u32, tsp: u32, step: f32, vol: u32) -> f32 {
    let n = (flags >> (12u + 4u * vol)) & 15u;
    if n <= 1u {
        return 0.0;
    }
    let tw = f32(8u << ((tsp >> 3u) & 7u));
    let r = step * tw * (f32((tsp >> 8u) & 15u) * 0.25);
    let e = i32((bitcast<u32>(r) >> 23u) & 255u) - 127;
    return f32(clamp(e, 0, i32(n) - 1));
}

// Couleur d'un pixel : couleurs interpolées, texel, TSP.
fn shade(flags: u32, tsp: u32, w: f32, base0: vec4<f32>, off0: vec4<f32>, textured: bool, texel: vec4<f32>, bump: bool, inside: bool) -> vec4<f32> {
    var base = base0;
    var off = off0;
    let has_off = (flags & F_OFF) != 0u;
    if !has_off {
        off = vec4<f32>(0.0);
    }
    if (tsp & (1u << 20u)) == 0u {
        base.a = 255.0;
    }
    if inside && (flags & F_TWO) == 0u && (f.shad & 256u) != 0u {
        let k = f32(f.shad & 255u) / 256.0;
        base = vec4<f32>(floor(base.rgb * k), base.a);
        off = vec4<f32>(floor(off.rgb * k), off.a);
    }
    var col = base;
    if textured {
        var tx = texel;
        if bump {
            let s = tx.g * (6.283185307 * 64.0 / 65536.0);
            let r = tx.b - off.b;
            let i = off.a + off.r * sin(s) + off.g * cos(s) * cos(r * (6.283185307 / 256.0));
            tx = vec4<f32>(255.0, 255.0, 255.0, floor(clamp(i, 0.0, 255.0)));
            off = vec4<f32>(0.0);
        }
        if (tsp & (1u << 19u)) != 0u {
            tx.a = 255.0;
        }
        switch (tsp >> 6u) & 3u {
            case 0u: {
                col = vec4<f32>(tx.rgb + off.rgb, tx.a);
            }
            case 1u: {
                col = vec4<f32>(mulr(tx.rgb, base.rgb) + off.rgb, tx.a);
            }
            case 2u: {
                col = vec4<f32>(mulr(tx.rgb, tx.aaa) + mulr(base.rgb, vec3<f32>(255.0 - tx.a)) + off.rgb, base.a);
            }
            default: {
                col = vec4<f32>(mulr(tx.rgb, base.rgb) + off.rgb, floor(tx.a * base.a * (1.0 / 255.0) + 0.5));
            }
        }
        col = min(col, vec4<f32>(255.0));
    }
    if (tsp & (1u << 21u)) != 0u {
        let lo = ch(f.clamp_min);
        col = clamp(col, lo, max(ch(f.clamp_max), lo));
    }
    switch (tsp >> 22u) & 3u {
        case 0u: {
            col = fogged(col, f.fog_ram, fog_level(w));
        }
        case 1u: {
            if has_off {
                col = fogged(col, f.fog_vert, off.a);
            }
        }
        case 3u: {
            col = vec4<f32>(ch(f.fog_ram).rgb, fog_level(w));
        }
        default: {}
    }
    return min(col, vec4<f32>(255.0));
}

// Texel filtré, arrondi comme le dessinateur logiciel : entier exact au plus proche, tronqué en bilinéaire.
fn texel0(uv: vec2<f32>, l: f32, tsp: u32) -> vec4<f32> {
    return floor(textureSampleLevel(t0, s0, uv, l) * 255.0 + select(0.5, 0.2, (tsp & 0x6000u) != 0u));
}
fn texel1(uv: vec2<f32>, l: f32, tsp: u32) -> vec4<f32> {
    return floor(textureSampleLevel(t1, s1, uv, l) * 255.0 + select(0.5, 0.2, (tsp & 0x6000u) != 0u));
}

// Pas de la texture : variations de u/w, v/w et 1/w (linéaires à l'écran).
fn tex_step(uv: vec2<f32>, dx: vec3<f32>, dy: vec3<f32>, inv: f32) -> f32 {
    let a = abs((dx.xy - uv * dx.z) * inv);
    let b = abs((dy.xy - uv * dy.z) * inv);
    return max(max(a.x, a.y), max(b.x, b.y));
}

// Plans du fond au pixel.
fn plane(i: u32, p: vec2<f32>) -> f32 {
    return f.bg[i].x + f.bg[i].y * p.x + f.bg[i].z * p.y;
}
fn plane4(i: u32, p: vec2<f32>) -> vec4<f32> {
    return f.bg[i] + f.bg[i + 1u] * p.x + f.bg[i + 2u] * p.y;
}

fn one(i: One) -> vec4<f32> {
    let dx = dpdx(i.a);
    let dy = dpdy(i.a);
    var a = i.a;
    var c = i.c;
    var o = i.o;
    let k = VOL == 1u && (i.d.z & F_TWO) != 0u;
    var st_dx = dx;
    var st_dy = dy;
    if BG {
        let p = i.pos.xy / f32(f.k);
        let b = 1u + select(0u, 8u, k);
        a = vec3<f32>(plane(b, p), plane(b + 1u, p), plane(0u, p));
        c = plane4(b + 2u, p);
        o = plane4(b + 5u, p);
        let q = 1.0 / f32(f.k);
        st_dx = vec3<f32>(f.bg[b].y, f.bg[b + 1u].y, f.bg[0].y) * q;
        st_dy = vec3<f32>(f.bg[b].z, f.bg[b + 1u].z, f.bg[0].z) * q;
    }
    let tsp = i.d.x;
    let inv = 1.0 / a.z;
    let uv = a.xy * inv;
    let textured = (i.d.z & select(F_TEX0, F_TEX1, k)) != 0u;
    var tx = vec4<f32>(0.0);
    if textured {
        let st = tex_step(uv, st_dx, st_dy, inv);
        if k {
            tx = texel1(uv, level(i.d.z, tsp, st, 1u), tsp);
        } else {
            tx = texel0(uv, level(i.d.z, tsp, st, 0u), tsp);
        }
    }
    return shade(i.d.z, tsp, a.z, rounded(c, inv), rounded(o, inv), textured, tx, (i.d.z & select(F_BUMP0, F_BUMP1, k)) != 0u, VOL == 1u);
}

// Mélange d'un pixel opaque avec l'image vide du premier passage.
fn over_zero(c: vec4<f32>, flags: u32, tsp: u32) -> vec4<f32> {
    if (flags & F_ZERO) == 0u {
        return c;
    }
    var k = 0.0;
    switch tsp >> 29u {
        case 1u, 3u, 7u: {
            k = 255.0;
        }
        case 4u: {
            k = c.a;
        }
        case 5u: {
            k = 255.0 - c.a;
        }
        default: {}
    }
    return floor(c * k * (1.0 / 255.0) + 0.5);
}

@fragment
fn fs(i: One) -> @location(0) vec4<f32> {
    let c = one(i);
    if PT && u32(c.a) < f.pt_ref {
        discard;
    }
    return over_zero(c, i.d.z, i.d.x) * (1.0 / 255.0);
}

// Perforés devant des volumes : profondeur seule d'abord, puis couleur (texel jugé hors des volumes).
@fragment
fn fs_pt_depth(i: One) {
    if u32(one(i).a) < f.pt_ref {
        discard;
    }
}
@fragment
fn fs_pt_two(i: Two) -> @location(0) vec4<f32> {
    let r = both(i);
    if u32(r.a.a) < f.pt_ref {
        discard;
    }
    return select(r.a, r.b, VOL == 1u) * (1.0 / 255.0);
}

struct Pair {
    a: vec4<f32>,
    b: vec4<f32>,
}
fn both(i: Two) -> Pair {
    var dx = vec3<f32>(dpdx(i.a));
    var dy = vec3<f32>(dpdy(i.a));
    var dx1 = dpdx(i.a1);
    var dy1 = dpdy(i.a1);
    var a = i.a;
    var c = i.c;
    var o = i.o;
    var a1 = i.a1;
    var c1 = i.c1;
    var o1 = i.o1;
    if BG {
        let p = i.pos.xy / f32(f.k);
        let q = 1.0 / f32(f.k);
        a = vec3<f32>(plane(1u, p), plane(2u, p), plane(0u, p));
        c = plane4(3u, p);
        o = plane4(6u, p);
        a1 = vec2<f32>(plane(9u, p), plane(10u, p));
        c1 = plane4(11u, p);
        o1 = plane4(14u, p);
        dx = vec3<f32>(f.bg[1].y, f.bg[2].y, f.bg[0].y) * q;
        dy = vec3<f32>(f.bg[1].z, f.bg[2].z, f.bg[0].z) * q;
        dx1 = vec2<f32>(f.bg[9].y, f.bg[10].y) * q;
        dy1 = vec2<f32>(f.bg[9].z, f.bg[10].z) * q;
    }
    let fl = i.d.z;
    let inv = 1.0 / a.z;
    let uv = a.xy * inv;
    let tex = (fl & F_TEX0) != 0u;
    var tx = vec4<f32>(0.0);
    if tex {
        tx = texel0(uv, level(fl, i.d.x, tex_step(uv, dx, dy, inv), 0u), i.d.x);
    }
    var r: Pair;
    let base = rounded(c, inv);
    let off = rounded(o, inv);
    let bump = (fl & F_BUMP0) != 0u;
    r.a = shade(fl, i.d.x, a.z, base, off, tex, tx, bump, false);
    r.b = r.a;
    if (fl & F_SHADOW) != 0u {
        if (fl & F_TWO) != 0u {
            let uv1 = a1 * inv;
            let tex1 = (fl & F_TEX1) != 0u;
            var u = vec4<f32>(0.0);
            if tex1 {
                let st = tex_step(uv1, vec3<f32>(dx1, dx.z), vec3<f32>(dy1, dy.z), inv);
                u = texel1(uv1, level(fl, i.d.y, st, 1u), i.d.y);
            }
            r.b = shade(fl, i.d.y, a.z, rounded(c1, inv), rounded(o1, inv), tex1, u, (fl & F_BUMP1) != 0u, true);
        } else {
            r.b = shade(fl, i.d.x, a.z, base, off, tex, tx, bump, true);
        }
    }
    return r;
}

fn packed(c: vec4<f32>) -> u32 {
    let v = vec4<u32>(c + 0.25);
    return (v.a << 24u) | (v.r << 16u) | (v.g << 8u) | v.b;
}

// Place pour `n` éléments (0 : aucune). D'ordinaire chaque primitive a un rectangle à elle dans le tampon : la
// place se calcule, sans opération atomique (partagées entre pixels, elles coûtaient l'essentiel du dessin).
// Sinon (rectangle trop grand pour ce qu'elle couvre) compteur de la tuile, parti du début de sa part.
const TILES = 4096u;
fn take(pos: vec2<f32>, r: vec3<u32>, n: u32) -> u32 {
    let p = vec2<u32>(pos);
    if r.z != 0u {
        let d = p - vec2<u32>(r.y & 0xFFFFu, r.y >> 16u);
        let w = r.z & 0xFFFFu;
        if d.x >= w || d.y >= (r.z >> 16u) {
            return 0u;
        }
        return r.x + (d.y * w + d.x) * n;
    }
    let t = p / f.tile;
    return atomicAdd(&heads[t.y * 64u + t.x], n);
}

// Fragment ajouté à la liste de son pixel : suivant, profondeur, primitive, couleur ; dans un volume
// modificateur, la couleur de dedans occupe l'élément d'après.
/*TOT*/
@fragment
fn fs_list(i: Two) {
    let r = both(i);
    if (i.d.z & F_PT) != 0u && u32(r.a.a) < f.pt_ref {
        discard;
    }
    let pair = (i.d.z & F_PAIR) != 0u;
    // Invisible : le mélange ne changerait rien.
    if (i.d.z & F_SKIP) != 0u && r.a.a == 0.0 {
        return;
    }
    let n = take(i.pos.xy, i.r, select(1u, 2u, pair));
    if n == 0u || n + 1u >= f.max_nodes {
        return;
    }
    let p = vec2<u32>(i.pos.xy);
    let old = atomicExchange(&heads[TILES + p.y * f.width + p.x], n);
    let z = select(i.pos.z, f.bd, BG);
    nodes[n] = vec4<u32>(old, bitcast<u32>(z), i.d.w, packed(r.a));
    if pair {
        nodes[n + 1u] = vec4<u32>(packed(r.b));
    }
}

// Triangle d'un volume modificateur, ou fin d'un volume.
struct Mark {
    @invariant @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) n: u32,
    @location(1) @interpolate(flat) r: vec3<u32>,
}
@vertex
fn vs_mark(@location(0) p: vec3<f32>, @location(7) d: vec4<u32>, @location(8) r: vec3<u32>) -> Mark {
    return Mark(place(p), d.w, r);
}
/*TOT*/
@fragment
fn fs_mark(i: Mark) {
    let t = vec2<u32>(i.pos.xy) / f.tile;
    if (i.n & 7u) == 5u && ((f.mask[t.y >> 1u][((t.y & 1u) << 1u) | (t.x >> 5u)] >> (t.x & 31u)) & 1u) == 0u {
        return;
    }
    let n = take(i.pos.xy, i.r, 1u);
    if n == 0u || n + 1u >= f.max_nodes {
        return;
    }
    let p = vec2<u32>(i.pos.xy);
    let old = atomicExchange(&heads[TILES + p.y * f.width + p.x], n);
    nodes[n] = vec4<u32>(old, bitcast<u32>(i.pos.z), i.n, 0u);
}
