// Dessin de la PlayStation par nuanceur de calcul : un fil par pixel fin de la VRAM, qui applique dans
// l'ordre les primitives de sa tuile (8 × 8 pixels de la console). Tout est en entiers, comme raster.rs.
// VRAM : un mot par pixel fin (16 bits utiles), 1024·k × 512·k ; le pixel fin (0, 0) de chaque pixel de la
// console porte exactement l'image de la résolution 1 (textures, palettes et relectures le lisent).

struct Params {
    k: u32,
    // Affichage et relecture : origine (pixels de la console), taille de la sortie, mode, facteur de sortie.
    sx: u32,
    sy: u32,
    w: u32,
    h: u32,
    mode: u32,
    ko: u32,
    pad: u32,
}

@group(0) @binding(0) var<storage, read_write> vram: array<u32>;
@group(0) @binding(1) var<storage, read> prims: array<u32>;
@group(0) @binding(2) var<storage, read> lists: array<u32>;
@group(0) @binding(3) var<storage, read> data: array<u32>;
@group(0) @binding(4) var<uniform> P: Params;

const PW: u32 = 24u;
// Agrandissement, figé dans le programme : les divisions et les restes par K deviennent des décalages ou des produits.
override K: u32 = 1u;

// Pixel de la console (résolution 1).
fn vr(x: u32, y: u32) -> u32 {
    return vram[(y & 511u) * K * K * 1024u + (x & 1023u) * K] & 0xFFFFu;
}

fn dither(x: u32, y: u32) -> i32 {
    var d = array<i32, 16>(-4, 0, -3, 1, 2, -2, 3, -1, -3, 1, -4, 0, 3, -1, 2, -2);
    return d[(y & 3u) * 4u + (x & 3u)];
}

// Composante de 8 bits (ou produit sur 9 bits) → 5 bits, tramage `d` compris.
fn lut(v: u32, d: i32) -> u32 {
    return u32(clamp((i32(v) + d) >> 3u, 0, 31));
}

fn blend(mode: u32, bg: u32, fg: u32) -> u32 {
    let b = bg & 0x7FFFu;
    var f = fg & 0x7FFFu;
    var r = 0u;
    if mode == 0u {
        r = ((b + f) - ((b ^ f) & 0x0421u)) >> 1u;
    } else if mode == 2u {
        let d = b - f + 0x108420u;
        let br = (d - ((b ^ f) & 0x108420u)) & 0x108420u;
        r = (d - br) & (br - (br >> 5u));
    } else {
        if mode == 3u {
            f = (f >> 2u) & 0x1CE7u;
        }
        let s = b + f;
        let c = (s - ((b ^ f) & 0x8421u)) & 0x8420u;
        r = (s - c) | (c - (c >> 5u));
    }
    return r & 0x7FFFu;
}

fn inside(a: vec2<i32>, b: vec2<i32>, p: vec2<i32>) -> bool {
    let d = b - a;
    let e = d.x * (p.y - a.y) - d.y * (p.x - a.x);
    // Bord haut ou gauche : compris.
    let bias = select(0, 1, d.y < 0 || (d.y == 0 && d.x > 0));
    return e + bias > 0;
}

fn vert(w: u32, k: i32) -> vec2<i32> {
    return vec2<i32>(i32(w << 16u) >> 16u, i32(w) >> 16u) * k;
}

// Division entière arrondie vers le bas (d > 0).
fn fdiv(n: i32, d: i32) -> i32 {
    let q = n / d;
    return select(q, q - 1, n < 0 && q * d != n);
}

// Dégradé (8.24) `n` de la primitive : valeur au pixel de la console, plus la part du pixel fin (triangles).
fn grad(p: u32, n: u32, x: u32, y: u32, jx: i32, jy: i32, tri: bool) -> u32 {
    let gx = prims[p + 13u + n];
    let gy = prims[p + 18u + n];
    var t = prims[p + 8u + n] + gx * x + gy * y;
    if K > 1u && tri {
        t += u32(((i32(gx) >> 4u) * jx + (i32(gy) >> 4u) * jy) / i32(K)) << 4u;
    }
    return t >> 24u;
}

@compute @workgroup_size(8, 8, 1)
fn draw(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let k = K;
    let a = wg.x * 3u;
    let tile = lists[a];
    let start = lists[a + 1u];
    let count = lists[a + 2u];
    let X = (tile & 127u) * 8u * k + (wg.y % k) * 8u + li.x;
    let Y = (tile >> 7u) * 8u * k + (wg.y / k) * 8u + li.y;
    let x = X / k;
    let y = Y / k;
    let jx = i32(X - x * k);
    let jy = i32(Y - y * k);
    let at = Y * 1024u * k + X;
    var px = vram[at] & 0xFFFFu;
    var dirty = false;
    for (var i = 0u; i < count; i++) {
        let p = lists[start + i] * PW;
        let h0 = prims[p];
        let h1 = prims[p + 1u];
        let cx = (x - (h0 & 1023u)) & 1023u;
        let cy = (y - ((h0 >> 10u) & 511u)) & 511u;
        if cx > (h1 & 1023u) || cy > ((h1 >> 10u) & 511u) {
            continue;
        }
        let kind = (h0 >> 19u) & 7u;
        let fl = h1 >> 19u;
        let set_mask = ((fl >> 9u) & 1u) << 15u;
        let check = (fl & 0x400u) != 0u;
        if kind >= 4u {
            // Copie dans la VRAM (4) ou données venues du processeur (5).
            if check && (px & 0x8000u) != 0u {
                continue;
            }
            var v = 0u;
            if kind == 4u && (fl & 1u) != 0u {
                // Copie sur place.
                v = px;
            } else if kind == 4u {
                let s = prims[p + 2u];
                let sx = ((s & 1023u) + cx) & 1023u;
                let sy = (((s >> 10u) & 511u) + cy) & 511u;
                v = vram[(sy * k + u32(jy)) * 1024u * k + sx * k + u32(jx)] & 0xFFFFu;
            } else {
                let o = prims[p + 5u];
                let ucx = (x - (o & 1023u)) & 1023u;
                let ucy = (y - ((o >> 10u) & 511u)) & 511u;
                let idx = ucy * prims[p + 6u] + ucx;
                let first = prims[p + 2u];
                if idx < first || idx >= prims[p + 3u] {
                    continue;
                }
                let d = prims[p + 4u] + idx - first;
                v = (data[d >> 1u] >> ((d & 1u) * 16u)) & 0xFFFFu;
            }
            px = v | set_mask;
            dirty = true;
            continue;
        }
        // Entrelacé : lignes de la trame affichée pas dessinées.
        if (fl & 0x1000u) != 0u && (y & 1u) == ((fl >> 11u) & 1u) {
            continue;
        }
        if kind == 3u {
            px = prims[p + 2u];
            dirty = true;
            continue;
        }
        var v = 0u;
        var semi = true;
        let dth = select(0, dither(x, y), (fl & 0x100u) != 0u);
        if kind == 2u {
            // Ligne : pas i le long du grand axe, autre coordonnée par la division exacte.
            let w2 = prims[p + 2u];
            let p0 = vec2<i32>(i32(w2 << 16u) >> 16u, i32(w2) >> 16u);
            let w3 = prims[p + 3u];
            let kk = i32(w3 & 2047u);
            let dl = i32(prims[p + 4u]);
            var n = 0;
            if kk > 0 {
                if (w3 & 0x800u) != 0u {
                    n = i32(x) - p0.x;
                    if n < 0 || n > kk {
                        continue;
                    }
                    let num = kk + 2 * n * dl;
                    if p0.y + fdiv(select(num, num - 1, dl < 0), 2 * kk) != i32(y) {
                        continue;
                    }
                } else {
                    n = (i32(y) - p0.y) * select(1, -1, (w3 & 0x1000u) != 0u);
                    if n < 0 || n > kk {
                        continue;
                    }
                    if p0.x + fdiv(kk + 2 * n * dl - 1, 2 * kk) != i32(x) {
                        continue;
                    }
                }
            } else if i32(x) != p0.x || i32(y) != p0.y {
                continue;
            }
            let cr = u32((i32(prims[p + 8u]) + n * i32(prims[p + 13u])) >> 12u) & 255u;
            let cg = u32((i32(prims[p + 9u]) + n * i32(prims[p + 14u])) >> 12u) & 255u;
            let cb = u32((i32(prims[p + 10u]) + n * i32(prims[p + 15u])) >> 12u) & 255u;
            v = lut(cr, dth) | (lut(cg, dth) << 5u) | (lut(cb, dth) << 10u);
        } else {
            if kind == 0u {
                let ki = i32(k);
                let va = vert(prims[p + 2u], ki);
                let vb = vert(prims[p + 3u], ki);
                let vc = vert(prims[p + 4u], ki);
                let q = vec2<i32>(i32(X), i32(Y));
                if !(inside(va, vb, q) && inside(vb, vc, q) && inside(vc, va, q)) {
                    continue;
                }
            }
            let flat = prims[p + 5u];
            var cr = flat & 255u;
            var cg = (flat >> 8u) & 255u;
            var cb = (flat >> 16u) & 255u;
            if (fl & 0x80u) != 0u {
                cr = grad(p, 0u, x, y, jx, jy, kind == 0u);
                cg = grad(p, 1u, x, y, jx, jy, kind == 0u);
                cb = grad(p, 2u, x, y, jx, jy, kind == 0u);
            }
            if (fl & 8u) != 0u {
                let t6 = prims[p + 6u];
                let win = prims[p + 7u];
                let tu = (grad(p, 3u, x, y, jx, jy, kind == 0u) & (win & 255u)) | ((win >> 8u) & 255u);
                let tv = (grad(p, 4u, x, y, jx, jy, kind == 0u) & ((win >> 16u) & 255u)) | (win >> 24u);
                let bx = (t6 & 15u) * 64u;
                let by = ((t6 >> 4u) & 1u) * 256u + tv;
                let mode = (fl >> 4u) & 3u;
                var tx = 0u;
                if mode == 0u {
                    let w = vr(bx + (tu >> 2u), by);
                    tx = vr(((t6 >> 5u) & 63u) * 16u + ((w >> ((tu & 3u) * 4u)) & 15u), (t6 >> 11u) & 511u);
                } else if mode == 1u {
                    let w = vr(bx + (tu >> 1u), by);
                    tx = vr(((t6 >> 5u) & 63u) * 16u + ((w >> ((tu & 1u) * 8u)) & 255u), (t6 >> 11u) & 511u);
                } else {
                    tx = vr(bx + tu, by);
                }
                if tx == 0u {
                    continue;
                }
                semi = (tx & 0x8000u) != 0u;
                if (fl & 0x40u) != 0u {
                    v = tx;
                } else {
                    let r = lut((((tx & 31u) * cr) >> 4u) & 511u, dth);
                    let gg = lut(((((tx >> 5u) & 31u) * cg) >> 4u) & 511u, dth);
                    let b = lut(((((tx >> 10u) & 31u) * cb) >> 4u) & 511u, dth);
                    v = r | (gg << 5u) | (b << 10u) | (tx & 0x8000u);
                }
            } else {
                v = lut(cr, dth) | (lut(cg, dth) << 5u) | (lut(cb, dth) << 10u);
            }
        }
        if check && (px & 0x8000u) != 0u {
            continue;
        }
        if (fl & 1u) != 0u && semi {
            v = blend((fl >> 1u) & 3u, px, v) | (v & 0x8000u);
        }
        px = v | set_mask;
        dirty = true;
    }
    if dirty {
        vram[at] = px;
    }
}

// --- sortie : image affichée et relectures (module à part, précédé de `Params`).

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> Q: Params;

fn sr(x: u32, y: u32) -> u32 {
    return src[(y & 511u) * Q.k * Q.k * 1024u + (x & 1023u) * Q.k] & 0xFFFFu;
}

// Image affichée (0xAABBGGRR) : 15 bits en résolution interne, 24 bits en résolution 1, ou noir.
@compute @workgroup_size(8, 8, 1)
fn present(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= Q.w || id.y >= Q.h {
        return;
    }
    var c = 0xFF000000u;
    if Q.mode == 0u {
        let k = Q.k;
        let ko = Q.ko;
        // Sortie plus grossière que la VRAM (ko = 1) : pixel fin (0, 0).
        let fx = ((Q.sx + id.x / ko) & 1023u) * k + select(0u, id.x % ko, ko == k);
        let fy = ((Q.sy + id.y / ko) & 511u) * k + select(0u, id.y % ko, ko == k);
        let v = src[fy * 1024u * k + fx];
        let r = v & 31u;
        let g = (v >> 5u) & 31u;
        let b = (v >> 10u) & 31u;
        c |= (r << 3u) | (r >> 2u) | (((g << 3u) | (g >> 2u)) << 8u) | (((b << 3u) | (b >> 2u)) << 16u);
    } else if Q.mode == 1u {
        let y = Q.sy + id.y;
        let i = Q.sx * 2u + id.x * 3u;
        let b0 = (sr(i >> 1u, y) >> ((i & 1u) * 8u)) & 255u;
        let b1 = (sr((i + 1u) >> 1u, y) >> (((i + 1u) & 1u) * 8u)) & 255u;
        let b2 = (sr((i + 2u) >> 1u, y) >> (((i + 2u) & 1u) * 8u)) & 255u;
        c |= b0 | (b1 << 8u) | (b2 << 16u);
    }
    dst[id.y * Q.w + id.x] = c;
}

// Relecture d'un rectangle de la VRAM en résolution 1 (un mot par pixel).
@compute @workgroup_size(8, 8, 1)
fn pack(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= Q.w || id.y >= Q.h {
        return;
    }
    dst[id.y * Q.w + id.x] = sr(Q.sx + id.x, Q.sy + id.y);
}
