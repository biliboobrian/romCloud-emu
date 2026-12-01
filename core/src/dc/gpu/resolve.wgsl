// Fin d'un passage : listes par pixel triées, mélangées à l'image opaque, et image écrite dans son tampon.

struct Rect {
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    // Image : largeur en pixels, finesse, drapeaux (2 : suite d'un autre passage, 4 : profondeur et seconde
    // image gardées pour le suivant, 8 : des opaques ou perforés en listes).
    width: u32,
    k: u32,
    flags: u32,
    pad: u32,
}
@group(0) @binding(0) var<uniform> r: Rect;
@group(0) @binding(1) var<storage, read_write> heads: array<u32>;
@group(0) @binding(2) var<storage, read_write> nodes: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> info: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<u32>;
@group(0) @binding(5) var<storage, read_write> aux: array<u32>;
@group(0) @binding(6) var<storage, read> tiles: array<u32>;
@group(0) @binding(7) var color: texture_2d<f32>;
@group(0) @binding(8) var depth_t: texture_depth_2d;

var<private> head: u32;
var<private> presort: bool;

// Élément : suivant, profondeur, primitive << 3 | phase, couleur. Phases : 0 opaque, 1 volume opaque, 2 fin
// d'un volume, 3 perforé, 4 transparent, 5 volume transparent.
fn phase(n: vec4<u32>) -> u32 {
    return n.z & 7u;
}
fn inf(n: vec4<u32>) -> u32 {
    return info[n.z >> 3u];
}
// Rang dans l'ordre : phases d'abord, puis profondeur (positive : ses bits sont dans le même ordre).
fn key(n: vec4<u32>) -> u32 {
    switch phase(n) {
        case 0u: { return 1u; }
        case 1u, 2u: { return 2u; }
        case 3u: { return 3u; }
        case 5u: { return 4u; }
        default: {}
    }
    return select(n.y + 6u, 5u, presort);
}
fn less(za: u32, na: u32, zb: u32, nb: u32) -> bool {
    return za < zb || (za == zb && na < nb);
}

// Élément courant : numéro (0 : fin) et lui-même.
struct Cur {
    i: u32,
    e: vec4<u32>,
}

// Tri par insertion dans la liste elle-même (pas de table : sa mise à zéro coûterait à chaque pixel).
fn sort() {
    var first = 0u;
    var fz = 0u;
    var fnn = 0u;
    var i = head;
    // Borne de sûreté : une liste abîmée ne doit pas arrêter le processeur graphique.
    var left = 20000u;
    while i != 0u && left != 0u {
        left -= 1u;
        let e = nodes[i];
        let z = key(e);
        let n = e.z >> 3u;
        if first == 0u || less(z, n, fz, fnn) {
            nodes[i].x = first;
            first = i;
            fz = z;
            fnn = n;
        } else {
            var prev = first;
            var at = nodes[first].x;
            while at != 0u && left != 0u {
                left -= 1u;
                let o = nodes[at];
                if less(z, n, key(o), o.z >> 3u) {
                    break;
                }
                prev = at;
                at = o.x;
            }
            nodes[i].x = at;
            nodes[prev].x = i;
        }
        i = e.x;
    }
    head = first;
}

fn start() -> Cur {
    return Cur(head, nodes[head]);
}
fn next(c: Cur) -> Cur {
    if c.e.x == 0u {
        return Cur(0u, vec4<u32>(0u));
    }
    return Cur(c.e.x, nodes[c.e.x]);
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
fn put(i: u32, n: vec4<u32>, v: u32, inside: bool) {
    if inside && (v & 0x8000u) != 0u {
        blend(info[(n.z >> 3u) + 1u] & 255u, nodes[i + 1u].x);
    } else {
        blend(v & 255u, n.w);
    }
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
        let ph = phase(c.e);
        if ph != 1u && ph != 2u {
            break;
        }
        if ph == 1u {
            s ^= u32(bitcast<f32>(c.e.y) > depth);
        } else if (inf(c.e) & 0x10000u) == 0u {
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
        let e = nodes[i];
        if phase(e) == 5u {
            v ^= u32(bitcast<f32>(e.y) > z);
        }
        i = e.x;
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
        sort();
        var c = start();
        if (r.flags & 8u) != 0u {
            // Opaques : le dernier fragment qui passe donne la couleur.
            var tag = 0u;
            var te = vec4<u32>(0u);
            while c.i != 0u && phase(c.e) == 0u {
                let z = bitcast<f32>(c.e.y);
                let v = inf(c.e);
                if depth_ok((v >> 8u) & 7u, z, depth) {
                    tag = c.i;
                    te = c.e;
                    if (v & 0x800u) == 0u {
                        depth = z;
                    }
                }
                c = next(c);
            }
            let from_ = c;
            let vol = volumes(c, depth);
            c = vol.c;
            if tag != 0u {
                put(tag, te, inf(te), vol.inside);
            }
            if c.i != 0u && phase(c.e) == 3u {
                tag = 0u;
                while c.i != 0u && phase(c.e) == 3u {
                    let z = bitcast<f32>(c.e.y);
                    if z >= depth {
                        tag = c.i;
                        te = c.e;
                        if (inf(c.e) & 0x800u) == 0u {
                            depth = z;
                        }
                    }
                    c = next(c);
                }
                if tag != 0u {
                    put(tag, te, inf(te), volumes(from_, depth).inside);
                }
            }
        }
        var any = false;
        while c.i != 0u && phase(c.e) == 5u {
            any = true;
            c = next(c);
        }
        while c.i != 0u {
            let z = bitcast<f32>(c.e.y);
            let v = inf(c.e);
            var pass_ = z >= depth;
            if presort {
                pass_ = depth_ok((v >> 8u) & 7u, z, depth);
            }
            if pass_ {
                put(c.i, c.e, v, any && (v & 0x8000u) != 0u && inside(z));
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
