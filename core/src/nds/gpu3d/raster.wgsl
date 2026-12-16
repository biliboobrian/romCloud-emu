// Moteur 3D de la DS par nuanceur de calcul : chaque pixel parcourt, dans l'ordre des polygones, les
// segments de sa ligne (préparés par le processeur, voir `spans.rs`) et refait les calculs du dessin
// logiciel (`raster.rs`) : entiers partout, flottants 64 bits et division refaits en entiers, produits
// flottants gardés hors des fusions (multiplication-addition) pour donner les mêmes bits.

struct U {
    w: u32,
    h: u32,
    k: u32,
    // Toujours 0 : empêche la fusion d'un produit et d'une somme (voir `nc`).
    zero: u32,
    // Essais : faute volontaire.
    fault: u32,
    // Composition : écran de la 3D (0 haut, 1 bas).
    screen: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> u: U;
// Réglages (80 mots), polygones (4 mots chacun), débuts des lignes dans `spans`.
@group(0) @binding(1) var<storage, read> scene: array<u32>;
// Textures (512 Ko) puis palettes (128 Ko).
@group(0) @binding(2) var<storage, read> vram: array<u32>;
// En-têtes (2 mots par segment) puis données (24 mots par segment).
@group(0) @binding(3) var<storage, read> spans: array<u32>;
@group(0) @binding(4) var<storage, read_write> o_color: array<u32>;
@group(0) @binding(5) var<storage, read_write> o_depth: array<u32>;
@group(0) @binding(6) var<storage, read_write> o_attr: array<u32>;
@group(0) @binding(7) var<storage, read_write> o_final: array<u32>;

const POLYS: u32 = 80u;
const STARTS: u32 = 8272u;
const TEXN: u32 = 0x80000u;
const PALN: u32 = 0x20000u;

const F_PERSP: u32 = 1u;
const F_FLAT: u32 = 2u;
const F_MASK: u32 = 4u;
const F_CLEAR: u32 = 8u;
const F_FULL: u32 = 16u;
const F_ZW: u32 = 32u;
const F_WBUF: u32 = 64u;
const F_FIX: u32 = 128u;
const F_EXACT: u32 = 256u;

fn rd8(at: u32) -> u32 {
    let a = at & (TEXN - 1u);
    return (vram[a >> 2u] >> ((a & 3u) * 8u)) & 0xFFu;
}
fn rd16(at: u32) -> u32 {
    return (vram[at >> 2u] >> ((at & 2u) * 8u)) & 0xFFFFu;
}
fn pal16(pal: u32, i: u32) -> u32 {
    return rd16(TEXN + ((pal + i * 2u) & (PALN - 2u)));
}
fn e6(v: u32) -> u32 {
    return select(0u, v * 2u + 1u, v != 0u);
}
fn rgb6(c: u32) -> u32 {
    return e6(c & 31u) | (e6((c >> 5u) & 31u) << 8u) | (e6((c >> 10u) & 31u) << 16u);
}

// --- Flottants refaits en entiers ---

// Produit gardé tel quel : sans cela le compilateur peut le fondre dans la somme qui suit (un seul arrondi).
fn nc(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ u.zero);
}

// 1 / x (x positif, normal), arrondi au plus proche comme le processeur.
fn recip(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    let be = (b >> 23u) & 0xFFu;
    let mi = (b & 0x7FFFFFu) | 0x800000u;
    var q = 0x80000000u / mi;
    var r = 0x80000000u % mi;
    r = r << 8u;
    q = (q << 8u) | (r / mi);
    r = r % mi;
    r = r << 8u;
    q = (q << 8u) | (r / mi);
    r = r % mi;
    if r * 2u > mi {
        q += 1u;
    }
    var e = 253u - be;
    if q >= 0x1000000u {
        q = q >> 1u;
        e += 1u;
    }
    return bitcast<f32>((e << 23u) | (q & 0x7FFFFFu));
}

// Flottant de 64 bits : (-1)^s × (h:l) × 2^e, mantisse de 53 bits (bit 20 de h posé) ou nulle.
struct D {
    s: u32,
    e: i32,
    h: u32,
    l: u32,
}

fn d_load(at: u32) -> D {
    let lo = spans[at];
    let hi = spans[at + 1u];
    let be = (hi >> 20u) & 0x7FFu;
    if be == 0u {
        return D(0u, 0, 0u, 0u);
    }
    return D(hi >> 31u, i32(be) - 1075, (hi & 0xFFFFFu) | 0x100000u, lo);
}

// x × f (f : bits d'un flottant de 32 bits), arrondi au plus proche pair.
fn d_mulf(x: D, fb: u32) -> D {
    let be = (fb >> 23u) & 0xFFu;
    if be == 0u || (x.h | x.l) == 0u {
        return D(0u, 0, 0u, 0u);
    }
    let m = (fb & 0x7FFFFFu) | 0x800000u;
    let b0 = m & 0xFFFFu;
    let b1 = m >> 16u;
    let a0 = x.l & 0xFFFFu;
    let a1 = x.l >> 16u;
    let a2 = x.h & 0xFFFFu;
    let a3 = x.h >> 16u;
    // Chiffres de 16 bits, colonne par colonne.
    var p = a0 * b0;
    let r0 = p & 0xFFFFu;
    var c = p >> 16u;
    p = a1 * b0;
    var q = a0 * b1;
    var s = (p & 0xFFFFu) + (q & 0xFFFFu) + c;
    let r1 = s & 0xFFFFu;
    c = (s >> 16u) + (p >> 16u) + (q >> 16u);
    p = a2 * b0;
    q = a1 * b1;
    s = (p & 0xFFFFu) + (q & 0xFFFFu) + c;
    let r2 = s & 0xFFFFu;
    c = (s >> 16u) + (p >> 16u) + (q >> 16u);
    p = a3 * b0;
    q = a2 * b1;
    s = (p & 0xFFFFu) + (q & 0xFFFFu) + c;
    let r3 = s & 0xFFFFu;
    c = (s >> 16u) + (p >> 16u) + (q >> 16u);
    let w2 = a3 * b1 + c;
    let w0 = r0 | (r1 << 16u);
    let w1 = r2 | (r3 << 16u);
    // Produit de 76 ou 77 bits ramené à 53.
    let sh = select(23u, 24u, ((w2 >> 12u) & 1u) != 0u);
    var l = (w0 >> sh) | (w1 << (32u - sh));
    var h = (w1 >> sh) | (w2 << (32u - sh));
    let guard = (w0 >> (sh - 1u)) & 1u;
    let sticky = (w0 & ((1u << (sh - 1u)) - 1u)) != 0u;
    var e = x.e + i32(be) - 150 + i32(sh);
    if guard == 1u && (sticky || (l & 1u) == 1u) {
        l += 1u;
        if l == 0u {
            h += 1u;
        }
        if h == 0x200000u {
            h = 0x100000u;
            e += 1;
        }
    }
    return D(x.s ^ (fb >> 31u), e, h, l);
}

fn d_add(x: D, y: D) -> D {
    if (x.h | x.l) == 0u {
        return y;
    }
    if (y.h | y.l) == 0u {
        return x;
    }
    var a = x;
    var b = y;
    if b.e > a.e || (b.e == a.e && (b.h > a.h || (b.h == a.h && b.l > a.l))) {
        a = y;
        b = x;
    }
    let d = u32(a.e - b.e);
    // Trois bits de plus : garde, arrondi, collant.
    var ah = (a.h << 3u) | (a.l >> 29u);
    var al = a.l << 3u;
    var bh = (b.h << 3u) | (b.l >> 29u);
    var bl = b.l << 3u;
    if d >= 64u {
        bl = 1u;
        bh = 0u;
    } else if d >= 32u {
        let n = d - 32u;
        var lost = bl != 0u;
        if n > 0u {
            lost = lost || (bh << (32u - n)) != 0u;
            bl = bh >> n;
        } else {
            bl = bh;
        }
        bh = 0u;
        if lost {
            bl |= 1u;
        }
    } else if d > 0u {
        let lost = (bl << (32u - d)) != 0u;
        bl = (bl >> d) | (bh << (32u - d));
        bh = bh >> d;
        if lost {
            bl |= 1u;
        }
    }
    var e = a.e;
    var hi: u32;
    var lo: u32;
    if a.s == b.s {
        lo = al + bl;
        hi = ah + bh + select(0u, 1u, lo < al);
        if (hi & 0x1000000u) != 0u {
            let st = lo & 1u;
            lo = (lo >> 1u) | (hi << 31u) | st;
            hi = hi >> 1u;
            e += 1;
        }
    } else {
        lo = al - bl;
        hi = ah - bh - select(0u, 1u, al < bl);
        if (hi | lo) == 0u {
            return D(0u, 0, 0u, 0u);
        }
        var n: u32;
        if hi != 0u {
            n = countLeadingZeros(hi) - 8u;
        } else {
            n = 24u + countLeadingZeros(lo);
        }
        if n >= 32u {
            if n > 32u {
                hi = lo << (n - 32u);
            } else {
                hi = lo;
            }
            lo = 0u;
        } else if n > 0u {
            hi = (hi << n) | (lo >> (32u - n));
            lo = lo << n;
        }
        e -= i32(n);
    }
    let grs = lo & 7u;
    var ml = (lo >> 3u) | (hi << 29u);
    var mh = hi >> 3u;
    if grs > 4u || (grs == 4u && (ml & 1u) == 1u) {
        ml += 1u;
        if ml == 0u {
            mh += 1u;
        }
        if mh == 0x200000u {
            mh = 0x100000u;
            e += 1;
        }
    }
    return D(a.s, e, mh, ml);
}

// Partie entière bornée à 0..0xFFFFFF.
fn d_trunc(x: D) -> u32 {
    if (x.h | x.l) == 0u || x.s == 1u {
        return 0u;
    }
    if x.e >= -28 {
        return 0xFFFFFFu;
    }
    let sh = u32(-x.e);
    if sh > 52u {
        return 0u;
    }
    var v: u32;
    if sh >= 32u {
        v = x.h >> (sh - 32u);
    } else {
        v = (x.l >> sh) | (x.h << (32u - sh));
    }
    return min(v, 0xFFFFFFu);
}

// --- Textures ---

fn wrap(v: i32, n: i32, repeat: bool, flip: bool) -> i32 {
    if !repeat {
        return clamp(v, 0, n - 1);
    }
    if flip && (v & n) != 0 {
        return n - 1 - (v & (n - 1));
    }
    return v & (n - 1);
}

fn mixc(a: u32, b: u32, x: u32, y: u32, d: u32) -> u32 {
    let r = ((a & 31u) * x + (b & 31u) * y) / d;
    let g = (((a >> 5u) & 31u) * x + ((b >> 5u) & 31u) * y) / d;
    let bl = (((a >> 10u) & 31u) * x + ((b >> 10u) & 31u) * y) / d;
    return r | (g << 5u) | (bl << 10u);
}

// Texel (couleur sur 6 bits par composante, opacité 0-31).
fn sample(param: u32, palw: u32, s0: i32, t0: i32) -> vec2<u32> {
    let fmt = (param >> 26u) & 7u;
    let base = (param & 0xFFFFu) << 3u;
    let pal = palw << select(4u, 3u, fmt == 2u);
    let w = i32(8u << ((param >> 20u) & 7u));
    let h = i32(8u << ((param >> 23u) & 7u));
    let s = wrap(s0, w, (param & 0x10000u) != 0u, (param & 0x40000u) != 0u);
    let t = wrap(t0, h, (param & 0x20000u) != 0u, (param & 0x80000u) != 0u);
    let i = u32(t * w + s);
    let zero = (param & 0x20000000u) != 0u;
    switch fmt {
        case 1u {
            let b = rd8(base + i);
            let a = b >> 5u;
            return vec2<u32>(rgb6(pal16(pal, b & 31u)), a * 4u + a / 2u);
        }
        case 2u {
            let c = (rd8(base + i / 4u) >> ((i % 4u) * 2u)) & 3u;
            return vec2<u32>(rgb6(pal16(pal, c)), select(31u, 0u, c == 0u && zero));
        }
        case 3u {
            let c = (rd8(base + i / 2u) >> ((i % 2u) * 4u)) & 15u;
            return vec2<u32>(rgb6(pal16(pal, c)), select(31u, 0u, c == 0u && zero));
        }
        case 4u {
            let c = rd8(base + i);
            return vec2<u32>(rgb6(pal16(pal, c)), select(31u, 0u, c == 0u && zero));
        }
        case 5u {
            let su = u32(s);
            let tu = u32(t);
            let at = base + ((tu & 0xFFFFFFFCu) * (u32(w) >> 2u)) + (su & 0xFFFFFFFCu) + (tu & 3u);
            let c = (rd8(at) >> ((su & 3u) * 2u)) & 3u;
            // Informations de palette : emplacement 1, à mi-vitesse.
            let block = at & 0xFFFFFFFCu;
            let info_at = 0x20000u + ((block & 0x1FFFFu) >> 1u) + select(0u, 0x10000u, (block & 0x40000u) != 0u);
            let info = rd8(info_at) | (rd8(info_at + 1u) << 8u);
            let p = (info & 0x3FFFu) * 2u;
            let m = info >> 14u;
            var v: u32;
            if c == 0u {
                v = pal16(pal, p);
            } else if c == 1u {
                v = pal16(pal, p + 1u);
            } else if c == 2u {
                if m == 0u || m == 2u {
                    v = pal16(pal, p + 2u);
                } else if m == 1u {
                    v = mixc(pal16(pal, p), pal16(pal, p + 1u), 1u, 1u, 2u);
                } else {
                    v = mixc(pal16(pal, p), pal16(pal, p + 1u), 5u, 3u, 8u);
                }
            } else {
                if m == 2u {
                    v = pal16(pal, p + 3u);
                } else if m == 3u {
                    v = mixc(pal16(pal, p), pal16(pal, p + 1u), 3u, 5u, 8u);
                } else {
                    return vec2<u32>(0u, 0u);
                }
            }
            return vec2<u32>(rgb6(v), 31u);
        }
        case 6u {
            let b = rd8(base + i);
            return vec2<u32>(rgb6(pal16(pal, b & 7u)), b >> 3u);
        }
        default {
            let c = rd8(base + i * 2u) | (rd8(base + i * 2u + 1u) << 8u);
            return vec2<u32>(rgb6(c), select(0u, 31u, (c & 0x8000u) != 0u));
        }
    }
}

fn pack3(v: vec3<u32>) -> u32 {
    return v.x | (v.y << 8u) | (v.z << 16u);
}
fn un3(c: u32) -> vec3<u32> {
    return vec3<u32>(c & 63u, (c >> 8u) & 63u, (c >> 16u) & 63u);
}

// Couleur du sommet et texel combinés selon le mode du polygone : (couleur, opacité).
fn shade(v: vec3<u32>, va: u32, tc: u32, ta: u32, mode: u32, disp: u32) -> vec2<u32> {
    let t = un3(tc);
    if mode == 1u {
        if ta == 31u {
            return vec2<u32>(pack3(t), va);
        }
        return vec2<u32>(pack3((t * ta + v * (31u - ta)) >> vec3<u32>(5u)), va);
    }
    let al = ((ta + 1u) * (va + 1u) - 1u) >> 5u;
    if mode == 2u {
        let tn = un3(rgb6(scene[48u + ((v.x >> 1u) & 31u)]));
        if (disp & 2u) != 0u {
            return vec2<u32>(pack3(min((((t + 1u) * (v.x + 1u) - 1u) >> vec3<u32>(6u)) + tn, vec3<u32>(63u))), al);
        }
        return vec2<u32>(pack3(((t + 1u) * (tn + 1u) - 1u) >> vec3<u32>(6u)), al);
    }
    return vec2<u32>(pack3(((t + 1u) * (v + 1u) - 1u) >> vec3<u32>(6u)), al);
}

@compute @workgroup_size(8, 8)
fn raster(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.w || gid.y >= u.h {
        return;
    }
    let x = i32(gid.x);
    let disp = scene[0];
    let cc = scene[1];
    // Fond : couleur unie ou image (emplacements de textures 2 et 3).
    var color: u32;
    var depth: u32;
    var attr: u32;
    let cid = ((cc >> 24u) & 63u) << 24u;
    if (disp & 0x4000u) != 0u {
        let ox = scene[3] & 0xFFu;
        let oy = scene[3] >> 8u;
        let i = ((((gid.y / u.k) + oy) & 255u) * 256u + (((gid.x / u.k) + ox) & 255u)) * 2u;
        let c = rd16(0x40000u + i);
        let d = rd16(0x60000u + i);
        color = rgb6(c) | select(0u, 31u << 24u, (c & 0x8000u) != 0u);
        depth = (d & 0x7FFFu) * 0x200u + 0x1FFu;
        attr = cid | (d & 0x8000u);
    } else {
        color = rgb6(cc) | (((cc >> 16u) & 31u) << 24u);
        depth = (scene[2] & 0x7FFFu) * 0x200u + 0x1FFu;
        attr = cid | (cc & 0x8000u);
    }
    var stencil = 0u;
    let first = scene[STARTS + gid.y];
    let last = scene[STARTS + gid.y + 1u];
    let heads = scene[STARTS + u.h + 1u];
    let aref = select(0u, scene[4], (disp & 4u) != 0u);
    let ki = i32(u.k);
    for (var n = first; n < last; n += 1u) {
        let h0 = spans[n * 2u];
        let h1 = spans[n * 2u + 1u];
        let fl = h1 >> 16u;
        if (fl & F_CLEAR) != 0u {
            stencil = 0u;
        }
        if gid.x < (h0 & 0xFFFFu) || gid.x >= (h0 >> 16u) {
            continue;
        }
        let pi = POLYS + (h1 & 0xFFFFu) * 4u;
        let pattr = scene[pi];
        let ptex = scene[pi + 1u];
        let d0 = heads + n * 24u;
        let xs = bitcast<i32>(spans[d0]);
        let xe = bitcast<i32>(spans[d0 + 1u]);
        let alpha = (pattr >> 16u) & 31u;
        let wire = alpha == 0u;
        if wire && !(x < xs + ki || x >= xe - ki || (fl & F_FULL) != 0u) {
            continue;
        }
        let kf = f32(x - xs);
        let a_iw = bitcast<f32>(spans[d0 + 2u]);
        let persp = (fl & F_PERSP) != 0u;
        var w = bitcast<f32>(spans[d0 + 4u]);
        if persp {
            w = recip(a_iw + nc(bitcast<f32>(spans[d0 + 3u]) * kf));
        }
        var z: u32;
        var fixed = false;
        if (fl & F_FIX) != 0u {
            // Virgule fixe (64 bits, 32 après la virgule) : départ + pente × pixels, sans passer par les flottants
            // de 64 bits, sauf tout près d'un entier (voir `fixed_z`).
            let kn = u32(x - xs);
            let dl = spans[d0 + 23u];
            let p0 = (dl & 0xFFFFu) * kn;
            let p1 = (dl >> 16u) * kn;
            let pl = p0 + (p1 << 16u);
            let ph = (p1 >> 16u) + select(0u, 1u, pl < p0) + spans[d0 + 16u] * kn;
            let zl = pl + spans[d0 + 21u];
            let zh = ph + spans[d0 + 22u] + select(0u, 1u, zl < pl);
            fixed = (fl & F_EXACT) != 0u || (zl + 8192u) >= 16384u;
            z = u32(clamp(bitcast<i32>(zh), 0, 0xFFFFFF));
        }
        if fixed {
            // Fait.
        } else if (fl & F_ZW) != 0u {
            let t = kf * bitcast<f32>(spans[d0 + 16u]);
            z = d_trunc(d_mulf(d_add(d_load(d0 + 17u), d_mulf(d_load(d0 + 19u), bitcast<u32>(t))), bitcast<u32>(w)));
        } else {
            z = d_trunc(d_add(d_load(d0 + 17u), d_mulf(d_load(d0 + 19u), bitcast<u32>(kf))));
        }
        if u.fault == 1u {
            z = min(z + 1u, 0xFFFFFFu);
        }
        let equal = (pattr & 0x4000u) != 0u;
        var zok: bool;
        if equal {
            let tol = select(0x200u, 0xFFu, (fl & F_WBUF) != 0u);
            zok = max(z, depth) - min(z, depth) <= tol;
        } else {
            zok = z < depth;
        }
        if (fl & F_MASK) != 0u {
            if !zok {
                stencil = 1u;
            }
            continue;
        }
        if !zok {
            continue;
        }
        let mode = (pattr >> 4u) & 3u;
        let id = (pattr >> 24u) & 63u;
        if mode == 3u && (stencil == 0u || ((attr >> 24u) & 63u) == id) && u.fault != 2u {
            continue;
        }
        var v: vec3<u32>;
        if (fl & F_FLAT) != 0u {
            v = un3(spans[d0 + 15u]);
        } else {
            let f = vec3<f32>(
                (bitcast<f32>(spans[d0 + 5u]) + nc(bitcast<f32>(spans[d0 + 10u]) * kf)) * w,
                (bitcast<f32>(spans[d0 + 6u]) + nc(bitcast<f32>(spans[d0 + 11u]) * kf)) * w,
                (bitcast<f32>(spans[d0 + 7u]) + nc(bitcast<f32>(spans[d0 + 12u]) * kf)) * w,
            );
            v = vec3<u32>(clamp(f, vec3<f32>(0.0), vec3<f32>(511.0))) >> vec3<u32>(3u);
        }
        let va = select(alpha, 31u, wire);
        var c: u32;
        var al: u32;
        let fmt = (ptex >> 26u) & 7u;
        if fmt != 0u && (disp & 1u) != 0u {
            let s = i32(floor((bitcast<f32>(spans[d0 + 8u]) + nc(bitcast<f32>(spans[d0 + 13u]) * kf)) * w)) >> 4u;
            let t = i32(floor((bitcast<f32>(spans[d0 + 9u]) + nc(bitcast<f32>(spans[d0 + 14u]) * kf)) * w)) >> 4u;
            let tx = sample(ptex, scene[pi + 2u], s + select(0, 1, u.fault == 3u), t);
            let r = shade(v, va, tx.x, tx.y, mode, disp);
            c = r.x;
            al = r.y;
        } else {
            al = va;
            if mode == 2u {
                let toon = rgb6(scene[48u + ((v.x >> 1u) & 31u)]);
                if (disp & 2u) != 0u {
                    c = pack3(min(vec3<u32>(v.x) + un3(toon), vec3<u32>(63u)));
                } else {
                    c = toon;
                }
            } else {
                c = pack3(v);
            }
        }
        if al <= aref {
            continue;
        }
        let pfog = pattr & 0x8000u;
        if al == 31u {
            color = c | (31u << 24u);
            depth = z;
            attr = (id << 24u) | pfog | 0x100u;
        } else {
            if (attr & 0x40u) != 0u && (attr & 63u) == id && u.fault != 4u {
                continue;
            }
            let da = (color >> 24u) & 31u;
            if da != 0u && (disp & 8u) != 0u {
                let o = un3(color);
                let m = (un3(c) * (al + 1u) + o * (31u - al)) >> vec3<u32>(5u);
                color = pack3(m) | (max(da, al) << 24u);
            } else {
                color = c | (al << 24u);
            }
            if (pattr & 0x800u) != 0u {
                depth = z;
            }
            attr = (attr & 0x3F000100u) | id | 0x40u | (attr & pfog);
        }
    }
    let o = gid.y * u.w + gid.x;
    o_color[o] = color;
    o_depth[o] = depth;
    o_attr[o] = attr;
}

fn fog_table(i: u32) -> u32 {
    return scene[8u + select(min(i - 1u, 31u), 0u, i == 0u)];
}

// Contours puis brouillard : image finale (6 bits par composante, opacité en 24-28).
@compute @workgroup_size(8, 8)
fn post(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.w || gid.y >= u.h {
        return;
    }
    let disp = scene[0];
    let o = gid.y * u.w + gid.x;
    var c = o_color[o];
    let a = o_attr[o];
    let z = o_depth[o];
    if (disp & 0x20u) != 0u && (a & 0x100u) != 0u {
        let id = (a >> 24u) & 63u;
        let cid = (scene[1] >> 24u) & 63u;
        let cz = (scene[2] & 0x7FFFu) * 0x200u + 0x1FFu;
        var mark = false;
        for (var n = 0u; n < 4u; n += 1u) {
            var p = vec2<i32>(gid.xy);
            let k = i32(u.k);
            switch n {
                case 0u { p.x -= k; }
                case 1u { p.x += k; }
                case 2u { p.y -= k; }
                default { p.y += k; }
            }
            var nid = cid;
            var nz = cz;
            if p.x >= 0 && p.y >= 0 && p.x < i32(u.w) && p.y < i32(u.h) {
                let q = u32(p.y) * u.w + u32(p.x);
                nid = (o_attr[q] >> 24u) & 63u;
                nz = o_depth[q];
            }
            if nid != id && z < nz {
                mark = true;
            }
        }
        if mark && u.fault != 5u {
            c = (c & 0xFF000000u) | rgb6(scene[40u + (id >> 3u)]);
        }
    }
    if (disp & 0x80u) != 0u && (a & 0x8000u) != 0u {
        let shift = (disp >> 8u) & 15u;
        let off = (scene[6] & 0x7FFFu) * 0x200u;
        let fc = un3(rgb6(scene[5]));
        let fa = (scene[5] >> 16u) & 31u;
        var id = 0u;
        var frac = 0u;
        if z >= off {
            // (z - off) / 4 décalé de `shift` : 37 bits au plus.
            let b = (z - off) >> 2u;
            var hi = 0u;
            if shift > 0u {
                hi = b >> (32u - shift);
            }
            let lo = b << shift;
            if hi != 0u || (lo >> 17u) >= 32u {
                id = 32u;
            } else {
                id = lo >> 17u;
                frac = lo & 0x1FFFFu;
            }
        }
        var d = (fog_table(id) * (0x20000u - frac) + fog_table(id + 1u) * frac) >> 17u;
        if d >= 127u {
            d = 128u;
        }
        if u.fault == 6u {
            d = d / 2u;
        }
        let al = (fa * d + ((c >> 24u) & 31u) * (128u - d)) >> 7u;
        var rgb = c & 0x3F3F3Fu;
        if (disp & 0x40u) == 0u {
            rgb = pack3((fc * d + un3(c) * (128u - d)) >> vec3<u32>(7u));
        }
        c = rgb | (al << 24u);
    }
    o_final[o] = c;
}
