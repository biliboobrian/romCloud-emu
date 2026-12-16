// VDP2, plans déjà calculés par le processeur (puces mobiles) : pour chaque point de la console, les trois
// premiers plans rangés par priorité (Render::mixed, vdp2.rs) ; ici la couche des sprites (image du VDP1, k fois
// plus fine) y est insérée, puis mélanges, ombres et décalages, comme dans vdp2.wgsl.

struct U {
    base: u32,
    n: u32,
    w: u32,
    k: u32,
    stride: u32,
    rows: u32,
    gw: u32,
    px: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> dat: array<u32>;
@group(0) @binding(3) var<storage, read> pal: array<u32>;
@group(0) @binding(4) var<storage, read> fb0: array<u32>;
@group(0) @binding(5) var<storage, read> fb1: array<u32>;
@group(0) @binding(6) var<storage, read_write> outb: array<u32>;

const CC: u32 = 0x08000000u;
const SHADOW: u32 = 0x80000000u;
const MSB: u32 = 0x80000000u;

fn bit(v: u32, n: u32) -> bool {
    return ((v >> n) & 1u) != 0u;
}
fn rgb15(c: u32) -> u32 {
    return ((c & 31u) << 3u) | ((c & 0x3E0u) << 6u) | ((c & 0x7C00u) << 9u);
}
fn fbr(second: bool, i: u32) -> u32 {
    if second {
        return fb1[i];
    }
    return fb0[i];
}

// --- Entiers de 64 bits (bas, haut), pour l'image du VDP1 en rotation ---

fn mulu(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    return vec2<u32>((p00 & 0xFFFFu) | (mid << 16u), a1 * b1 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}
fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}
// Coordonnée entière : (a + d × h + p) >> 16.
fn turned(at: u32, h: u32) -> i32 {
    let d = vec2<u32>(dat[at + 2u], dat[at + 3u]);
    var m = mulu(h, d.x);
    m.y += h * d.y;
    let s = add64(add64(vec2<u32>(dat[at], dat[at + 1u]), m), vec2<u32>(dat[at + 4u], dat[at + 5u]));
    return bitcast<i32>((s.x >> 16u) | (s.y << 16u));
}

fn effect(ctl: u32, w: u32) -> bool {
    let conj = (ctl & 0x80u) != 0u;
    var r = conj;
    for (var i = 0u; i < 3u; i++) {
        if (ctl & (2u << (2u * i))) != 0u {
            let e = ((w & (1u << i)) != 0u) == ((ctl & (1u << (2u * i))) == 0u);
            if conj {
                r = r && e;
            } else {
                r = r || e;
            }
        }
    }
    return r;
}
fn blend(a: u32, b: u32, r: u32) -> u32 {
    let p = 31u - r;
    let q = r + 1u;
    let rb = (((a & 0xFF00FFu) * p + (b & 0xFF00FFu) * q) >> 5u) & 0xFF00FFu;
    let g = (((a & 0xFF00u) * p + (b & 0xFF00u) * q) >> 5u) & 0xFF00u;
    return rb | g;
}
fn sum(a: u32, b: u32) -> u32 {
    let r = min((a & 0xFFu) + (b & 0xFFu), 255u);
    let g = min(((a >> 8u) & 0xFFu) + ((b >> 8u) & 0xFFu), 255u);
    let bl = min(((a >> 16u) & 0xFFu) + ((b >> 16u) & 0xFFu), 255u);
    return r | (g << 8u) | (bl << 16u);
}

// Sprite : couleur, priorité (24-26), mélange (27), ombre (31) ; rapport de mélange ; fenêtre des sprites.
struct Sp {
    v: u32,
    ratio: u32,
    win: u32,
}

@compute @workgroup_size(8, 8)
fn mixed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    if gid.y >= u.n {
        return;
    }
    let l = u.base + gid.y * 32u;
    let f = dat[l];
    let w1 = dat[l + 1u];
    let w2 = dat[l + 2u];
    if x >= (w2 & 0xFFFFu) || x >= u.w {
        return;
    }
    let k = u.k;
    let orow = w1 & 0xFFFFu;
    if (orow + 1u) * k > u.rows {
        return;
    }
    let obase = orow * k * u.stride + x * k;
    let bk = dat[l + 3u];
    if !bit(f, 0u) {
        for (var sy = 0u; sy < k; sy++) {
            for (var sx = 0u; sx < k; sx++) {
                outb[obase + sy * u.stride + sx] = 0xFF000000u | bk;
            }
        }
        return;
    }
    let hires = bit(f, 1u);
    let second_fb = bit(f, 15u);
    let tvm = (f >> 16u) & 7u;
    let turn = tvm == 2u || tvm == 3u;
    let byte = tvm == 1u || tvm == 3u;
    let fmt = dat[l + 4u];
    let prios = dat[l + 5u];
    let cram = w2 >> 16u;
    let row = w1 >> 16u;
    let gw = u.gw * k;
    let sets = dat[l + 13u];
    let per = dat[l + 11u];
    let at = u.px + dat[l + 28u] + x * 4u;
    let a0 = vec4<u32>(dat[at], dat[at + 1u], dat[at + 2u], dat[at + 3u]);
    var fxy = 0u;
    var fin = false;
    if turn {
        let h = select(x, x / 2u, hires);
        let fx = turned(l + 16u, h);
        let fy = turned(l + 22u, h);
        fin = fx >= 0 && fx < 512 && fy >= 0 && fy < select(256, 512, byte);
        fxy = select(0u, bitcast<u32>(fy) * k * gw + bitcast<u32>(fx) * k, fin);
    }
    // Pour un point de la console, le résultat ne dépend que de la valeur lue dans l'image du VDP1 : les
    // points fins de même valeur que le précédent le reprennent.
    var pv = 0xFFFFFFFFu;
    var pc = 0u;
    for (var sy = 0u; sy < k; sy++) {
        for (var sx = 0u; sx < k; sx++) {
            // Point de l'image du VDP1.
            let xs = x * k + sx;
            var v = 0u;
            if turn {
                if fin {
                    v = fbr(second_fb, fxy);
                }
            } else if byte {
                v = fbr(second_fb, (row * k + sy) * gw + (select(xs * 2u, xs, hires) & (1024u * k - 1u)));
            } else {
                v = fbr(second_fb, (row * k + sy) * gw + select(xs, xs / 2u, hires));
            }
            v &= select(0xFFFFu, 0xFFu, byte);
            if v == pv {
                outb[obase + sy * u.stride + sx] = pc;
                continue;
            }
            var s = 0u;
            var ratio = 0u;
            var win = a0.w & 3u;
            if v != 0u {
                let direct = bit(f, 2u) && !byte && (v & 0x8000u) != 0u;
                let shadow_bit = !direct && bit(f, 19u) && (v & 0x8000u) != 0u;
                let window = bit(f, 3u);
                if shadow_bit && window {
                    win |= 4u;
                }
                var pr = prios & 7u;
                var col = 0u;
                var cci = 0u;
                var shade = false;
                var keep = true;
                if direct {
                    col = rgb15(v);
                } else {
                    let dcm = (1u << ((fmt >> 16u) & 15u)) - 1u;
                    let dc = v & dcm;
                    let pi = (v >> (fmt & 15u)) & ((1u << ((fmt >> 4u) & 15u)) - 1u);
                    pr = (prios >> (3u * pi)) & 7u;
                    cci = (v >> ((fmt >> 8u) & 15u)) & ((1u << ((fmt >> 12u) & 15u)) - 1u);
                    if dc == 0u {
                        shade = shadow_bit && !window && bit(f, 4u);
                        keep = shade;
                    } else if dc == dcm - 1u {
                        shade = true;
                    } else {
                        col = pal[(dc + cram) & 0x7FFu];
                    }
                }
                if pr != 0u && keep {
                    if shade {
                        s = SHADOW | (pr << 24u);
                    } else {
                        let cond = (f >> 6u) & 3u;
                        let ccn = (f >> 8u) & 7u;
                        var cc = bit(f, 5u);
                        if cond == 0u {
                            cc = cc && pr <= ccn;
                        } else if cond == 1u {
                            cc = cc && pr == ccn;
                        } else if cond == 2u {
                            cc = cc && pr >= ccn;
                        } else {
                            cc = cc && (direct || (col & MSB) != 0u);
                        }
                        var c = col & 0xFFFFFFu;
                        if shadow_bit && !window {
                            c = (c & 0xFEFEFEu) >> 1u;
                        }
                        s = c | (pr << 24u) | select(0u, CC, cc);
                        ratio = (dat[l + 6u + (cci >> 2u)] >> (8u * (cci & 3u))) & 31u;
                    }
                }
            }
            let sctl = (sets >> 8u) & 0xFFu;
            if (sctl & 0x2Au) != 0u && effect(sctl, win) {
                s = 0u;
            }
            // Plans (masqués par la fenêtre des sprites ou non), puis insertion du sprite.
            var a = a0;
            if (win & 4u) != 0u && bit(sets, 16u) {
                let at2 = at + u.w * 4u;
                a = vec4<u32>(dat[at2], dat[at2 + 1u], dat[at2 + 2u], a0.w);
            }
            var t0 = a.x;
            var t1 = a.y;
            var t2 = a.z;
            var shadow = 0u;
            let ps = (s >> 24u) & 7u;
            if (s & SHADOW) != 0u {
                shadow = ps;
            } else if s != 0u {
                if ps >= ((t0 >> 24u) & 7u) {
                    t2 = t1;
                    t1 = t0;
                    t0 = s;
                } else if ps >= ((t1 >> 24u) & 7u) {
                    t2 = t1;
                    t1 = s;
                } else if ps >= ((t2 >> 24u) & 7u) {
                    t2 = s;
                }
            }
            let who = (t0 >> 28u) & 7u;
            var c = t0 & 0xFFFFFFu;
            let ccwin = sets & 0xFFu;
            if (t0 & CC) != 0u && who != 6u && ((ccwin & 0x2Au) == 0u || !effect(ccwin, win)) {
                let sk = (t1 >> 28u) & 7u;
                var second = t1 & 0xFFFFFFu;
                let r1 = select((dat[l + 8u + (who >> 2u)] >> (8u * (who & 3u))) & 31u, ratio, who == 0u);
                var r2 = select((dat[l + 8u + (sk >> 2u)] >> (8u * (sk & 3u))) & 31u, ratio, sk == 0u);
                if bit(per, who) {
                    var lcol = dat[l + 10u];
                    let lc = (a0.w >> 8u) & 0xFFu;
                    if who == 1u && (lc & 0x80u) != 0u {
                        lcol = pal[(dat[l + 12u] >> 16u) | (lc & 0x7Fu)] & 0xFFFFFFu;
                    }
                    if bit(f, 14u) {
                        second = blend(lcol, second, 15u);
                    } else {
                        second = lcol;
                    }
                    r2 = (dat[l + 9u] >> 24u) & 31u;
                } else if bit(f, 13u) && sk != 6u && bit(per, 8u + sk) {
                    second = blend(second, t2 & 0xFFFFFFu, 15u);
                }
                if bit(f, 11u) {
                    c = sum(c, second);
                } else {
                    c = blend(c, second, select(r1, r2, bit(f, 12u)));
                }
            }
            if shadow != 0u && shadow >= ((t0 >> 24u) & 7u) && who != 0u && bit(per, 16u + who) {
                c = (c & 0xFEFEFEu) >> 1u;
            }
            if bit(per, 24u + who) {
                let o = dat[l + 14u + ((dat[l + 12u] >> who) & 1u)];
                let o0 = bitcast<i32>(o << 23u) >> 23u;
                let o1 = bitcast<i32>(o << 14u) >> 23u;
                let o2 = bitcast<i32>(o << 5u) >> 23u;
                let r = u32(clamp(i32(c & 0xFFu) + o0, 0, 255));
                let g = u32(clamp(i32((c >> 8u) & 0xFFu) + o1, 0, 255));
                let b = u32(clamp(i32((c >> 16u) & 0xFFu) + o2, 0, 255));
                c = r | (g << 8u) | (b << 16u);
            }
            pv = v;
            pc = 0xFF000000u | c;
            outb[obase + sy * u.stride + sx] = pc;
        }
    }
}
