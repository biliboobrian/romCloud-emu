// Fin d'un passage : listes par pixel triées, mélangées à l'image opaque, et image écrite dans son tampon.

struct Rect {
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    // Image : largeur en pixels, finesse, drapeaux (2 : suite d'un autre passage, 4 : profondeur et seconde
    // image gardées pour le suivant).
    width: u32,
    k: u32,
    flags: u32,
    pad: u32,
}
@group(0) @binding(0) var<uniform> r: Rect;
@group(0) @binding(1) var<storage, read_write> heads: array<u32>;
@group(0) @binding(2) var<storage, read> nodes: array<u32>;
@group(0) @binding(3) var<storage, read> info: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<u32>;
@group(0) @binding(5) var<storage, read_write> aux: array<u32>;
@group(0) @binding(6) var<storage, read> tiles: array<u32>;
@group(0) @binding(7) var color: texture_2d<f32>;
@group(0) @binding(8) var depth_t: texture_depth_2d;

const N = 24u;
var<private> kz: array<f32, 24>;
var<private> kn: array<u32, 24>;
var<private> ix: array<u32, 24>;
var<private> count: u32;
var<private> head: u32;
var<private> presort: bool;

// Curseur dans l'ordre : rang (peu d'éléments) ou dernière clé rendue.
struct Cur {
    pos: u32,
    z: f32,
    n: u32,
    i: u32,
}

// Phases : 0 opaque, 1 volume opaque, 2 fin d'un volume, 3 perforé, 4 transparent, 5 volume transparent.
fn inf(i: u32) -> u32 {
    return info[nodes[i * 4u + 2u]];
}
fn phase(i: u32) -> u32 {
    return (inf(i) >> 12u) & 7u;
}
fn key(i: u32) -> f32 {
    switch phase(i) {
        case 0u: { return -8.0; }
        case 1u, 2u: { return -7.0; }
        case 3u: { return -6.0; }
        case 5u: { return -5.0; }
        default: {}
    }
    if presort {
        return -4.0;
    }
    return bitcast<f32>(nodes[i * 4u + 1u]);
}
fn less(za: f32, na: u32, zb: f32, nb: u32) -> bool {
    return za < zb || (za == zb && na < nb);
}

fn gather() {
    count = 0u;
    var i = head;
    while i != 0u {
        if count < N {
            let z = key(i);
            let n = nodes[i * 4u + 2u];
            var j = count;
            while j > 0u && less(z, n, kz[j - 1u], kn[j - 1u]) {
                kz[j] = kz[j - 1u];
                kn[j] = kn[j - 1u];
                ix[j] = ix[j - 1u];
                j -= 1u;
            }
            kz[j] = z;
            kn[j] = n;
            ix[j] = i;
        }
        count += 1u;
        i = nodes[i * 4u];
    }
}

fn next(c: Cur) -> Cur {
    if count <= N {
        if c.pos < count {
            return Cur(c.pos + 1u, 0.0, 0u, ix[c.pos]);
        }
        return Cur(c.pos, 0.0, 0u, 0u);
    }
    // Plus d'éléments que la table : le suivant est cherché dans toute la liste.
    var best = 0u;
    var bz = 0.0;
    var bn = 0u;
    var i = head;
    while i != 0u {
        let z = key(i);
        let n = nodes[i * 4u + 2u];
        if less(c.z, c.n, z, n) && (best == 0u || less(z, n, bz, bn)) {
            best = i;
            bz = z;
            bn = n;
        }
        i = nodes[i * 4u];
    }
    return Cur(0u, bz, bn, best);
}

fn depth_ok(mode: u32, z: f32, d: f32) -> bool {
    switch mode {
        case 0u: { return false; }
        case 1u: { return z < d; }
        case 2u: { return z == d; }
        case 3u: { return z <= d; }
        case 4u: { return z > d; }
        case 5u: { return z != d; }
        case 6u: { return z >= d; }
        default: { return true; }
    }
}

fn split(v: u32) -> vec4<u32> {
    return vec4<u32>((v >> 16u) & 255u, (v >> 8u) & 255u, v & 255u, v >> 24u);
}
fn join(c: vec4<u32>) -> u32 {
    return (c.a << 24u) | (c.r << 16u) | (c.g << 8u) | c.b;
}
fn mul(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let t = a * b + 128u;
    return (t + (t >> vec4<u32>(8u))) >> vec4<u32>(8u);
}
fn factor(k: u32, other: vec4<u32>, sa: u32, da: u32) -> vec4<u32> {
    switch k {
        case 0u: { return vec4<u32>(0u); }
        case 1u: { return vec4<u32>(255u); }
        case 2u: { return other; }
        case 3u: { return 255u - other; }
        case 4u: { return vec4<u32>(sa); }
        case 5u: { return vec4<u32>(255u - sa); }
        case 6u: { return vec4<u32>(da); }
        default: { return vec4<u32>(255u - da); }
    }
}

var<private> c0: u32;
var<private> c1: u32;

fn blend(b: u32, s: u32) {
    let src = select(s, c1, (b & 2u) != 0u);
    let dst = select(c0, c1, (b & 1u) != 0u);
    let df = (b >> 2u) & 7u;
    let sf = (b >> 5u) & 7u;
    var v = src;
    if sf != 1u || df != 0u {
        let p = split(src);
        let q = split(dst);
        v = join(min(mul(p, factor(sf, q, p.a, q.a)) + mul(q, factor(df, p, p.a, q.a)), vec4<u32>(255u)));
    }
    if (b & 1u) != 0u {
        c1 = v;
    } else {
        c0 = v;
    }
}

// Couleur et mélange d'un élément, dedans ou hors des volumes.
fn put(i: u32, inside: bool) {
    let v = inf(i);
    let in_ = inside && (v & 0x8000u) != 0u;
    blend(info[nodes[i * 4u + 2u] + u32(in_)] & 255u, nodes[i * 4u + select(3u, 4u, in_)]);
}

struct Vols {
    c: Cur,
    inside: bool,
}
// Volumes opaques : parité, puis fin de chaque volume.
fn volumes(c0_: Cur, depth: f32) -> Vols {
    var c = c0_;
    var s = 0u;
    while c.i != 0u {
        let ph = phase(c.i);
        if ph != 1u && ph != 2u {
            break;
        }
        if ph == 1u {
            s ^= u32(bitcast<f32>(nodes[c.i * 4u + 1u]) > depth);
        } else if (inf(c.i) & 0x10000u) == 0u {
            s = ((s << 1u) | s) & 2u;
        } else {
            s = s & (s << 1u) & 2u;
        }
        c = next(c);
    }
    return Vols(c, (s & 2u) != 0u);
}

fn inside(z: f32) -> bool {
    var v = 0u;
    var i = head;
    while i != 0u {
        if phase(i) == 5u {
            v ^= u32(bitcast<f32>(nodes[i * 4u + 1u]) > z);
        }
        i = nodes[i * 4u];
    }
    return v != 0u;
}

fn word(c: vec4<f32>) -> u32 {
    return join(vec4<u32>(c * 255.0 + 0.5));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= r.w || g.y >= r.h {
        return;
    }
    let p = vec2<u32>(r.x0 + g.x, r.y0 + g.y);
    let at = p.y * r.width + p.x;
    head = heads[4096u + at];
    c0 = word(textureLoad(color, p, 0));
    if head == 0u && (r.flags & 4u) == 0u {
        out[at] = c0;
        return;
    }
    var depth = textureLoad(depth_t, p, 0);
    if (r.flags & 2u) != 0u {
        c1 = aux[at * 2u + 1u];
    }
    if head != 0u {
        heads[4096u + at] = 0u;
        let t = p / (32u * r.k);
        presort = (tiles[t.y * 64u + t.x] & 1u) != 0u;
        gather();
        var c = next(Cur(0u, -100.0, 0u, 0u));
        // Opaques : le dernier fragment qui passe donne la couleur.
        var tag = 0u;
        while c.i != 0u && phase(c.i) == 0u {
            let z = bitcast<f32>(nodes[c.i * 4u + 1u]);
            let v = inf(c.i);
            if depth_ok((v >> 8u) & 7u, z, depth) {
                tag = c.i;
                if (v & 0x800u) == 0u {
                    depth = z;
                }
            }
            c = next(c);
        }
        let start = c;
        let vol = volumes(c, depth);
        c = vol.c;
        if tag != 0u {
            put(tag, vol.inside);
        }
        if c.i != 0u && phase(c.i) == 3u {
            tag = 0u;
            while c.i != 0u && phase(c.i) == 3u {
                let z = bitcast<f32>(nodes[c.i * 4u + 1u]);
                if z >= depth {
                    tag = c.i;
                    if (inf(c.i) & 0x800u) == 0u {
                        depth = z;
                    }
                }
                c = next(c);
            }
            if tag != 0u {
                put(tag, volumes(start, depth).inside);
            }
        }
        var any = false;
        while c.i != 0u && phase(c.i) == 5u {
            any = true;
            c = next(c);
        }
        while c.i != 0u {
            let z = bitcast<f32>(nodes[c.i * 4u + 1u]);
            let v = inf(c.i);
            var pass_ = z >= depth;
            if presort {
                pass_ = depth_ok((v >> 8u) & 7u, z, depth);
            }
            if pass_ {
                put(c.i, any && (v & 0x8000u) != 0u && inside(z));
                if presort && (v & 0x800u) == 0u {
                    depth = z;
                }
            }
            c = next(c);
        }
    }
    out[at] = c0;
    if (r.flags & 4u) != 0u {
        aux[at * 2u] = bitcast<u32>(depth);
        aux[at * 2u + 1u] = c1;
    }
}
