// VDP1 : un fil par point de l'image (agrandie k fois) ; il applique dans l'ordre les commandes de sa tuile.
// Une commande de dessin est un quadrilatère parcouru comme par le matériel : des lignes de AD à BC, chacune
// tracée point par point. Le fil cherche les lignes qui passent par son point (intervalle prudent tiré de la
// forme du quadrilatère, puis essai exact en entiers sur les extrémités calculées par le processeur).

struct U {
    k: u32,
    gw: u32,
    gh: u32,
    // 0 : points de 16 bits (512 × 256) ; 1 : 8 bits (1024 × 256) ; 2 : 8 bits (512 × 512).
    form: u32,
    ox: u32,
    oy: u32,
    ntx: u32,
    tile_base: u32,
    cmd_base: u32,
    p0: u32,
    p1: u32,
    p2: u32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> dat: array<u32>;
@group(0) @binding(2) var<storage, read> vram: array<u32>;
@group(0) @binding(3) var<storage, read_write> fb: array<u32>;
@group(0) @binding(4) var<storage, read_write> rb: array<u32>;

// Agrandissement, figé dans le programme (divisions et restes par K sans division).
override K: u32 = 1u;

const NONE: u32 = 0x80000000u;
const F_GOURAUD: u32 = 0x10u;
const F_MESH: u32 = 0x20u;
const F_MON: u32 = 0x40u;
const F_DIE: u32 = 0x80u;
const F_AA: u32 = 0x200u;
const F_TEX: u32 = 0x1000u;
const F_SPD: u32 = 0x10000u;
const F_ECD: u32 = 0x20000u;
const F_FLIPX: u32 = 0x40000u;
const F_FLIPY: u32 = 0x80000u;
const F_ENDS: u32 = 0x100000u;
// Lignes toutes horizontales, une par rang (ou toutes verticales, une par colonne) : celle du point se
// calcule, sans recherche.
const F_ROWS: u32 = 0x200000u;
const F_COLS: u32 = 0x400000u;
const SKIP: i32 = -32768;

fn pt(v: u32) -> vec2<i32> {
    return vec2<i32>(bitcast<i32>(v << 16u) >> 16u, bitcast<i32>(v) >> 16u);
}
fn vb(a: u32) -> u32 {
    let m = a & 0x7FFFFu;
    return (vram[m >> 2u] >> ((m & 3u) * 8u)) & 0xFFu;
}
fn vw(a: u32) -> u32 {
    let m = a & 0x7FFFEu;
    let w = vram[m >> 2u] >> ((m & 2u) * 8u);
    return ((w & 0xFFu) << 8u) | ((w >> 8u) & 0xFFu);
}
fn cross2(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}
// Racines de A t² + B t + C dans [0, 1] (0 quand il n'y en a pas : borne sans effet).
fn roots(a: f32, b: f32, c: f32) -> vec2<f32> {
    var r = vec2<f32>(0.0, 0.0);
    let disc = b * b - 4.0 * a * c;
    if disc >= 0.0 {
        let sq = sqrt(disc);
        let q = -0.5 * (b + select(-sq, sq, b >= 0.0));
        if abs(a) > 0.0 {
            r.x = q / a;
        }
        if abs(q) > 0.0 {
            r.y = c / q;
        }
    }
    if !(r.x >= 0.0 && r.x <= 1.0) {
        r.x = 0.0;
    }
    if !(r.y >= 0.0 && r.y <= 1.0) {
        r.y = 0.0;
    }
    return r;
}

// Ligne de l à r : rang du point p dans le tracé (pas du motif), ou -1 s'il n'en fait pas partie.
var<private> line_n: u32;
fn hit(l: vec2<i32>, r: vec2<i32>, p: vec2<i32>, aa: bool) -> i32 {
    let d = r - l;
    let q = p - l;
    let ad = abs(d);
    let sg = sign(d);
    line_n = u32(max(ad.x, ad.y));
    var jm: i32;
    var minor: i32;
    var smin: i32;
    var amin: u32;
    var amaj: u32;
    let xmaj = ad.x >= ad.y;
    if xmaj {
        jm = q.x * sg.x;
        minor = q.y;
        smin = sg.y;
        amin = u32(ad.y);
        amaj = u32(ad.x);
        if sg.x == 0 && q.x != 0 {
            return -1;
        }
    } else {
        jm = q.y * sg.y;
        minor = q.x;
        smin = sg.x;
        amin = u32(ad.x);
        amaj = u32(ad.y);
    }
    if jm < 0 || jm > i32(amaj) {
        return -1;
    }
    if amaj == 0u {
        return select(-1, 0, minor == 0);
    }
    if amin == 0u {
        return select(-1, jm, minor == 0);
    }
    // Écart du point au tracé, en fractions de rang (2·amaj = un rang) : le rang tracé est celui du point quand il
    // tombe dans [0, 2·amaj[ (la division du tracé, sans la faire).
    let two = 2 * i32(amaj);
    let low = 2 * i32(amin);
    let e = low * jm + i32(amaj) - minor * smin * two;
    if e >= 0 && e < two {
        return jm;
    }
    if !aa {
        return -1;
    }
    // Point de plus au changement de rang : à côté du point suivant ou du point précédent selon le sens.
    let before = (sg.x == sg.y) == xmaj;
    if before {
        if jm >= 1 && e >= two && e < two + low {
            return jm;
        }
    } else {
        if jm + 1 <= i32(amaj) && e < 0 && e + low >= 0 {
            return jm + 1;
        }
    }
    return -1;
}

// Quotient entier (vers zéro) de petites valeurs (moins de 2^21) par un même diviseur : quotient flottant, corrigé d'une
// unité au besoin.
fn div3(a: vec3<i32>, n: i32) -> vec3<i32> {
    let m = abs(a);
    var q = vec3<i32>(vec3<f32>(m) * (1.0 / f32(n)));
    let r = m - q * n;
    q += select(vec3<i32>(0), vec3<i32>(1), r >= vec3<i32>(n)) - select(vec3<i32>(0), vec3<i32>(1), r < vec3<i32>(0));
    return select(q, -q, a < vec3<i32>(0));
}

fn unpack3(lo: u32, hi: u32) -> vec3<i32> {
    return vec3<i32>(i32(lo & 0x1FFFFFu), i32((lo >> 21u) | ((hi & 0x3FFu) << 11u)), i32(hi >> 10u));
}

// Point du motif (ou couleur unie) au pas `jt` de la ligne `i` ; NONE : transparent.
fn texel(h: u32, f: u32, i: u32, n: u32, jt: u32) -> u32 {
    let colr = dat[h + 1u] & 0xFFFFu;
    if (f & F_TEX) == 0u {
        return colr;
    }
    let w = (dat[h + 1u] >> 16u) & 0x3FFu;
    let hh = dat[h + 2u] >> 20u;
    let src = dat[h + 2u] & 0xFFFFFu;
    var v = i * hh / (n + 1u);
    if (f & F_FLIPY) != 0u {
        v = hh - 1u - v;
    }
    // Échelle 1 : le pas à 16 bits de fraction du tracé logiciel ; au-delà, la division exacte (le pas
    // tronqué décalerait les points du motif aux échelles qui ne sont pas des puissances de deux).
    let ustep = (w << 16u) / (line_n + 1u);
    var x = (ustep * jt) >> 16u;
    if K > 1u {
        x = jt * w / (line_n + 1u);
    }
    if (f & F_FLIPX) != 0u {
        x = w - 1u - x;
    }
    let mode = (f >> 13u) & 7u;
    let off = w * v;
    var raw: u32;
    var end: bool;
    var col: u32;
    if mode < 2u {
        let b = vb(src + off / 2u + x / 2u);
        raw = select(b & 15u, b >> 4u, (x & 1u) == 0u);
        end = raw == 15u;
        if mode == 0u {
            col = (colr & 0xFFF0u) | raw;
        } else {
            col = vw(colr * 8u + raw * 2u);
        }
    } else if mode < 5u {
        raw = vb(src + off + x);
        end = raw == 0xFFu;
        if mode == 2u {
            col = (colr & 0xFFC0u) | (raw & 0x3Fu);
        } else if mode == 3u {
            col = (colr & 0xFF80u) | (raw & 0x7Fu);
        } else {
            col = (colr & 0xFF00u) | raw;
        }
    } else {
        raw = vw(src + off * 2u + x * 2u);
        end = raw == 0x7FFFu;
        col = raw;
    }
    if raw == 0u && (f & F_SPD) == 0u {
        return NONE;
    }
    if (f & F_ECD) == 0u {
        if end {
            return NONE;
        }
        if (f & F_ENDS) != 0u && x >= dat[dat[h + 5u] + v] {
            return NONE;
        }
    }
    return col;
}

fn shade(c: u32, g: vec3<i32>) -> u32 {
    let r = u32(clamp(i32(c & 31u) + (g.x >> 16u) - 16, 0, 31));
    let gg = u32(clamp(i32((c >> 5u) & 31u) + (g.y >> 16u) - 16, 0, 31));
    let b = u32(clamp(i32((c >> 10u) & 31u) + (g.z >> 16u) - 16, 0, 31));
    return (c & 0x8000u) | r | (gg << 5u) | (b << 10u);
}

fn plot(old: u32, c0: u32, f: u32, g: vec3<i32>) -> u32 {
    if u.form != 0u {
        if (f & F_MON) != 0u {
            return old | 0x80u;
        }
        return c0 & 0xFFu;
    }
    if (f & F_MON) != 0u {
        return old | 0x8000u;
    }
    var c = c0 & 0xFFFFu;
    if (f & F_GOURAUD) != 0u {
        c = shade(c, g);
    }
    let calc = (f >> 2u) & 3u;
    if calc == 0u {
        return c;
    }
    if calc == 1u {
        if (old & 0x8000u) != 0u {
            return ((old >> 1u) & 0x3DEFu) | 0x8000u;
        }
        return old;
    }
    if calc == 2u {
        return ((c >> 1u) & 0x3DEFu) | (c & 0x8000u);
    }
    if (old & 0x8000u) != 0u {
        return (((old & 0x7BDEu) >> 1u) + ((c & 0x7BDEu) >> 1u) + (old & c & 0x421u)) | (c & 0x8000u);
    }
    return c;
}

fn quad(h: u32, old: u32, ex: u32, ey: u32) -> u32 {
    let f = dat[h];
    let nx = i32(ex / K);
    var ny = i32(ey / K);
    var py = i32(ey);
    if (f & F_DIE) != 0u {
        ny = ny * 2 + i32((f >> 8u) & 1u);
        py = ny * i32(K) + i32(ey % K);
    }
    let p = vec2<i32>(i32(ex), py);
    let sc = dat[h + 6u];
    if nx > i32(sc & 0xFFFFu) || ny > i32(sc >> 16u) {
        return old;
    }
    let um = (f >> 10u) & 3u;
    if um != 0u {
        let c0 = pt(dat[h + 7u]);
        let c1 = pt(dat[h + 8u]);
        let inside = nx >= c0.x && nx <= c1.x && ny >= c0.y && ny <= c1.y;
        if inside != (um == 1u) {
            return old;
        }
    }
    if (f & F_MESH) != 0u && ((nx ^ ny) & 1) != 0 {
        return old;
    }
    let b0 = pt(dat[h + 13u]);
    let b1 = pt(dat[h + 14u]);
    if p.x < b0.x || p.y < b0.y || p.x > b1.x || p.y > b1.y {
        return old;
    }
    let n = dat[h + 3u];
    let aa = (f & F_AA) != 0u;
    // Écart du point à la ligne t (produit en croix), polynôme de degré 2 en t.
    let a = vec2<f32>(pt(dat[h + 9u]));
    let b = vec2<f32>(pt(dat[h + 10u]));
    let c = vec2<f32>(pt(dat[h + 11u]));
    let e = vec2<f32>(pt(dat[h + 12u]));
    let q = vec2<f32>(p) - a;
    let uu = b - a;
    let s = e - a;
    let w = c - b - s;
    let c0 = cross2(uu, q);
    let b0f = cross2(w, q) - cross2(uu, s);
    let a0 = -cross2(w, s);
    let de = c - e;
    let mmax = max(max(abs(uu.x), abs(uu.y)), max(abs(de.x), abs(de.y)));
    let tol = (select(1.5, 2.5, aa) * mmax + 8.0) * 1.05 + 2.0;
    // Une seule boucle pour les deux cas : le corps recopié deux fois coûte jusqu'à 48 % sur Adreno.
    let straight = (f & (F_ROWS | F_COLS)) != 0u;
    var r0 = vec2<f32>(0.0);
    var r1 = vec2<f32>(0.0);
    if !straight {
        r0 = roots(a0, b0f, c0 - tol);
        r1 = roots(a0, b0f, c0 + tol);
    }
    // Bornes triées.
    var t0 = min(r0.x, r0.y);
    var t1 = max(r0.x, r0.y);
    var t2 = min(r1.x, r1.y);
    var t3 = max(r1.x, r1.y);
    let lo = min(t0, t2);
    let hi = max(t1, t3);
    let m0 = max(t0, t2);
    let m1 = min(t1, t3);
    var bd = array<f32, 6>(0.0, lo, min(m0, m1), max(m0, m1), hi, 1.0);
    let stride = select(2u, 6u, (f & F_GOURAUD) != 0u);
    let lines = dat[h + 4u];
    let nf = f32(n);
    let d = abs(p - pt(dat[h + 9u]));
    let own = min(select(d.x, d.y, (f & F_ROWS) != 0u), i32(n));
    var px = old;
    var next = 0;
    for (var z = 0u; z < 5u; z++) {
        let mid = 0.5 * (bd[z] + bd[z + 1u]);
        if !straight && abs((a0 * mid + b0f) * mid + c0) > tol {
            continue;
        }
        var i = max(select(i32(floor(bd[z] * nf)) - 1, own, straight), next);
        let last = select(min(i32(ceil(bd[z + 1u] * nf)) + 1, i32(n)), own, straight);
        for (; i <= last; i++) {
            let at = lines + u32(i) * stride;
            let l = pt(dat[at]);
            if l.x == SKIP {
                continue;
            }
            let r = pt(dat[at + 1u]);
            let mn = min(l, r) - vec2<i32>(1, 1);
            let mx = max(l, r) + vec2<i32>(1, 1);
            if p.x < mn.x || p.y < mn.y || p.x > mx.x || p.y > mx.y {
                continue;
            }
            let jt = hit(l, r, p, aa);
            if jt < 0 {
                continue;
            }
            let col = texel(h, f, u32(i), n, u32(jt));
            if (col & NONE) != 0u {
                continue;
            }
            var g = vec3<i32>(0, 0, 0);
            if (f & F_GOURAUD) != 0u {
                let ga = unpack3(dat[at + 2u], dat[at + 3u]);
                let gb = unpack3(dat[at + 4u], dat[at + 5u]);
                g = ga;
                if line_n > 0u {
                    g = ga + div3(gb - ga, i32(line_n)) * jt;
                }
            }
            px = plot(px, col, f, g);
        }
        if straight {
            break;
        }
        next = max(next, last + 1);
    }
    return px;
}

fn floor_div(a: i32, r: i32) -> i32 {
    if a >= 0 {
        return a / r;
    }
    return -((-a + r - 1) / r);
}

// Mot de l'image (512 par rang) où se trouve le point, et moitié du mot pour les points de 8 bits.
fn word_of(ex: u32, ey: u32) -> u32 {
    let pi = (ey / K) * u.gw + ex / K;
    return select(pi, pi >> 1u, u.form != 0u);
}
fn part(v: u32, ex: u32) -> u32 {
    if u.form == 0u {
        return v & 0xFFFFu;
    }
    return select(v & 0xFFu, (v >> 8u) & 0xFFu, ((ex / K) & 1u) == 0u);
}

// Effacement : rangs y1 à y3, mots x1 à x3 de chacun (rangs de `rw` mots).
fn fill(h: u32, old: u32, ex: u32, ey: u32) -> u32 {
    let wi = i32(word_of(ex, ey));
    let x1 = i32(dat[h + 2u] & 0xFFFFu);
    let x3 = i32(dat[h + 2u] >> 16u);
    let y1 = i32(dat[h + 3u] & 0xFFFFu);
    let y3 = i32(dat[h + 3u] >> 16u);
    let rw = i32(dat[h + 4u]);
    if x1 >= x3 {
        return old;
    }
    let lo = max(floor_div(wi - x3, rw) + 1, y1);
    var hi = min(min(floor_div(wi - x1, rw), y3), (0x20000 - x3) / rw);
    if rw == 512 {
        hi = min(hi, 255);
    }
    if lo > hi {
        return old;
    }
    return part(dat[h + 1u], ex);
}

// Mots écrits par le programme (bit 16 : écrit).
fn upload(h: u32, old: u32, ex: u32, ey: u32) -> u32 {
    let wi = word_of(ex, ey);
    let first = dat[h + 2u] * 512u;
    if wi < first || wi >= first + dat[h + 3u] * 512u {
        return old;
    }
    let v = dat[dat[h + 1u] + wi - first];
    if (v & 0x10000u) == 0u {
        return old;
    }
    return part(v, ex);
}

@compute @workgroup_size(8, 8)
fn draw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ex = gid.x + u.ox;
    let ey = gid.y + u.oy;
    let w = u.gw * K;
    if ex >= w || ey >= u.gh * K {
        return;
    }
    let tile = u.tile_base + 2u * ((gid.y >> 3u) * u.ntx + (gid.x >> 3u));
    let cnt = dat[tile + 1u];
    if cnt == 0u {
        return;
    }
    let off = dat[tile];
    let idx = ey * w + ex;
    var px = fb[idx];
    for (var t = 0u; t < cnt; t++) {
        let h = u.cmd_base + dat[off + t] * 16u;
        let kind = dat[h] & 3u;
        if kind == 0u {
            px = quad(h, px, ex, ey);
        } else if kind == 1u {
            px = fill(h, px, ex, ey);
        } else {
            px = upload(h, px, ex, ey);
        }
    }
    fb[idx] = px;
}

// Image ramenée à la taille de la console : un mot par fil.
@compute @workgroup_size(8, 8)
fn pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let wi = gid.y * 512u + gid.x;
    if gid.x >= 512u || gid.y >= 256u {
        return;
    }
    let w = u.gw * u.k;
    if u.form == 0u {
        rb[wi] = fb[gid.y * u.k * w + gid.x * u.k] & 0xFFFFu;
        return;
    }
    let pi = wi * 2u;
    let y = pi / u.gw;
    let x = pi % u.gw;
    let at = y * u.k * w + x * u.k;
    rb[wi] = ((fb[at] & 0xFFu) << 8u) | (fb[at + u.k] & 0xFFu);
}
