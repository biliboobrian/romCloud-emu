// VDP2 : calque de vdp2.rs. Un fil par point de la console ; les plans y sont calculés une fois, puis les
// k × k points de sortie sont composés avec la couche des sprites (image du VDP1, k fois plus fine).

struct U {
    base: u32,
    n: u32,
    w: u32,
    k: u32,
    stride: u32,
    rows: u32,
    gw: u32,
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> dat: array<u32>;
@group(0) @binding(2) var<storage, read> vram: array<u32>;
@group(0) @binding(3) var<storage, read> pal: array<u32>;
@group(0) @binding(4) var<storage, read> fb0: array<u32>;
@group(0) @binding(5) var<storage, read> fb1: array<u32>;
@group(0) @binding(6) var<storage, read_write> outb: array<u32>;

const CC: u32 = 0x08000000u;
const SHADOW: u32 = 0x10000000u;
const MSB: u32 = 0x80000000u;

var<private> L: u32;
var<private> LWD: u32;
var<private> HIRES: bool;
var<private> VY: i32;
var<private> FBI: u32;
var<private> TVM: u32;
var<private> DBL: bool;
var<private> DIE: bool;
var<private> FIELD: u32;
var<private> LY: u32;

fn reg(o: u32) -> u32 {
    return (dat[L + (o >> 2u)] >> ((o & 2u) << 3u)) & 0xFFFFu;
}
fn v8(a: u32) -> u32 {
    let m = a & 0x7FFFFu;
    return (vram[m >> 2u] >> ((m & 3u) * 8u)) & 0xFFu;
}
fn v16(a: u32) -> u32 {
    let m = a & 0x7FFFEu;
    let w = vram[m >> 2u] >> ((m & 2u) * 8u);
    return ((w & 0xFFu) << 8u) | ((w >> 8u) & 0xFFu);
}
fn v32(a: u32) -> u32 {
    return (v16(a) << 16u) | v16(a + 2u);
}
fn color(i: u32) -> u32 {
    return pal[i & 0x7FFu];
}
fn cb(i: u32) -> u32 {
    return (pal[2048u + (i >> 2u)] >> ((i & 3u) * 8u)) & 0xFFu;
}
fn fbr(i: u32) -> u32 {
    if FBI == 0u {
        return fb0[i];
    }
    return fb1[i];
}
fn rgb15(c: u32) -> u32 {
    return ((c & 31u) << 3u) | ((c & 0x3E0u) << 6u) | ((c & 0x7C00u) << 9u);
}

// --- Entiers de 64 bits (bas, haut) ---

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
// a (étendu avec son signe) × b, 64 bits bas.
fn muls(a: i32, b: vec2<u32>) -> vec2<u32> {
    let au = bitcast<u32>(a);
    var p = mulu(au, b.x);
    p.y += au * b.y;
    if a < 0 {
        p.y -= b.x;
    }
    return p;
}
fn sar16(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>((a.x >> 16u) | (a.y << 16u), bitcast<u32>(bitcast<i32>(a.y) >> 16u));
}
fn ext(a: i32) -> vec2<u32> {
    return vec2<u32>(bitcast<u32>(a), bitcast<u32>(a >> 31u));
}
fn mid32(a: vec2<u32>) -> i32 {
    return bitcast<i32>((a.x >> 16u) | (a.y << 16u));
}
// Paramètre i du jeu de rotation k : x, y, dx, dy, xp, yp, kx, ky, ka, dka.
fn rot(k: u32, i: u32) -> vec2<u32> {
    let b = L + 76u + 20u * k + 2u * i;
    return vec2<u32>(dat[b], dat[b + 1u]);
}

// --- Fenêtres ---

fn winbits(x: u32) -> u32 {
    var r = 0u;
    let sh = select(1u, 0u, HIRES);
    for (var k = 0u; k < 2u; k++) {
        let o = 0xC0u + 8u * k;
        let ys = i32(reg(o + 2u) & 0x3FFu);
        let ye = i32(reg(o + 6u) & 0x3FFu);
        if VY < ys || VY > ye {
            continue;
        }
        var xs = reg(o);
        var xe = reg(o + 4u);
        let t = 0xD8u + 4u * k;
        if (reg(t) & 0x8000u) != 0u {
            let a = (((reg(t) & 7u) << 16u) | (reg(t + 2u) & 0xFFFEu)) << 1u;
            let v = v32(a + 4u * u32(VY));
            xs = v >> 16u;
            xe = v & 0xFFFFu;
            if xs == 0xFFFFu || xe == 0xFFFFu || (xe & 0x8000u) != 0u {
                continue;
            }
        }
        xs = (xs & 0x3FFu) >> sh;
        xe = (xe & 0x3FFu) >> sh;
        if x >= xs && x <= min(xe, LWD - 1u) {
            r |= 1u << k;
        }
    }
    return r;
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
fn masked(ctl: u32, v: u32, w: u32) -> u32 {
    if (ctl & 0x2Au) != 0u && effect(ctl, w) {
        return 0u;
    }
    return v;
}

// --- Plans ---

struct Plane {
    colors: u32,
    bitmap: bool,
    big: bool,
    pnc: u32,
    cram: u32,
    bmp: u32,
    bmsz: u32,
    map_off: u32,
    plsz: u32,
    opaque: bool,
    prio: u32,
    sfpr: u32,
    sfcc: u32,
    cc: bool,
    code: u32,
    mapreg: u32,
    nplanes: u32,
}

fn special(q: Plane, n: u32) -> Plane {
    var p = q;
    p.sfpr = (reg(0xEAu) >> (2u * n)) & 3u;
    p.sfcc = (reg(0xEEu) >> (2u * n)) & 3u;
    p.cc = ((reg(0xECu) >> n) & 1u) != 0u;
    let b = (reg(0x24u) >> n) & 1u;
    p.code = (reg(0x26u) >> (8u * b)) & 0xFFu;
    p.opaque = ((reg(0x20u) >> (8u + n)) & 1u) != 0u;
    if n == 4u {
        p.cram = (reg(0xE6u) & 7u) << 8u;
    } else {
        p.cram = ((reg(0xE4u) >> (4u * n)) & 7u) << 8u;
    }
    if n == 4u {
        p.prio = reg(0xFCu) & 7u;
    } else {
        p.prio = (reg(0xF8u + (n & 2u)) >> (8u * (n & 1u))) & 7u;
    }
    return p;
}
fn rot_maps(q: Plane, k: u32) -> Plane {
    var p = q;
    p.map_off = (reg(0x3Eu) >> (4u * k)) & 7u;
    p.plsz = (reg(0x3Au) >> (8u + 4u * k)) & 3u;
    p.mapreg = 0x50u + 0x10u * k;
    p.nplanes = 4u;
    return p;
}
fn plane_nbg(n: u32) -> Plane {
    var p: Plane;
    let a = reg(0x28u);
    let b = reg(0x2Au);
    p.bitmap = false;
    p.bmsz = 0u;
    if n == 0u {
        p.big = (a & 1u) != 0u;
        p.bitmap = (a & 2u) != 0u;
        p.bmsz = (a >> 2u) & 3u;
        p.colors = (a >> 4u) & 7u;
    } else if n == 1u {
        p.big = ((a >> 8u) & 1u) != 0u;
        p.bitmap = ((a >> 9u) & 1u) != 0u;
        p.bmsz = (a >> 10u) & 3u;
        p.colors = (a >> 12u) & 3u;
    } else if n == 2u {
        p.big = (b & 1u) != 0u;
        p.colors = (b >> 1u) & 1u;
    } else {
        p.big = ((b >> 4u) & 1u) != 0u;
        p.colors = (b >> 5u) & 1u;
    }
    p.pnc = reg(0x30u + 2u * n);
    p.bmp = (reg(0x2Cu) >> (8u * (n & 1u))) & 0x3Fu;
    p.map_off = (reg(0x3Cu) >> (4u * n)) & 7u;
    p.plsz = (reg(0x3Au) >> (2u * n)) & 3u;
    p.mapreg = 0x40u + 4u * n;
    p.nplanes = 2u;
    return special(p, n);
}
fn plane_rbg0(k: u32) -> Plane {
    var p: Plane;
    let b = reg(0x2Au);
    p.big = ((b >> 8u) & 1u) != 0u;
    p.bitmap = ((b >> 9u) & 1u) != 0u;
    p.bmsz = (b >> 10u) & 1u;
    p.colors = (b >> 12u) & 7u;
    p.pnc = reg(0x38u);
    p.bmp = reg(0x2Eu) & 0x3Fu;
    return special(rot_maps(p, k), 4u);
}
fn plane_rbg1() -> Plane {
    var p = plane_nbg(0u);
    p.bitmap = false;
    return rot_maps(p, 1u);
}
fn depth_of(colors: u32) -> u32 {
    if colors == 0u {
        return 0x20u;
    }
    if colors == 1u {
        return 0x40u;
    }
    if colors < 4u {
        return 0x80u;
    }
    return 0x100u;
}

fn finish(p: Plane, col: u32, code: u32, spr: bool, scc: bool) -> u32 {
    let hit = ((p.code >> ((code >> 1u) & 7u)) & 1u) != 0u;
    var prio = p.prio;
    if p.sfpr == 1u {
        prio = (p.prio & 6u) | u32(spr);
    } else if p.sfpr >= 2u {
        prio = (p.prio & 6u) | u32(spr && hit);
    }
    if prio == 0u {
        return 0u;
    }
    var cc = p.cc;
    if p.sfcc == 1u {
        cc = cc && scc;
    } else if p.sfcc == 2u {
        cc = cc && scc && hit;
    } else if p.sfcc == 3u {
        cc = cc && (col & MSB) != 0u;
    }
    return (col & 0xFFFFFFu) | (prio << 24u) | select(0u, CC, cc);
}

// Point `i` du rang de 8 points à l'adresse `a`.
fn decode(p: Plane, a: u32, pl: u32, spr: bool, scc: bool, flip: bool, i: u32) -> u32 {
    let k = select(i, 7u - i, flip);
    if p.colors == 0u {
        let b = v8(a + k / 2u);
        let t = select(b & 15u, b >> 4u, (k & 1u) == 0u);
        if t == 0u && !p.opaque {
            return 0u;
        }
        return finish(p, color(((pl << 4u) | t) + p.cram), t, spr, scc);
    }
    if p.colors == 1u {
        let t = v8(a + k);
        if t == 0u && !p.opaque {
            return 0u;
        }
        return finish(p, color((((pl & 0x70u) << 4u) | t) + p.cram), t, spr, scc);
    }
    if p.colors == 2u {
        let t = v16(a + 2u * k) & 0x7FFu;
        if t == 0u && !p.opaque {
            return 0u;
        }
        return finish(p, color(t + p.cram), t, spr, scc);
    }
    if p.colors == 3u {
        let t = v16(a + 2u * k);
        if (t & 0x8000u) == 0u && !p.opaque {
            return 0u;
        }
        return finish(p, rgb15(t) | MSB, 0u, spr, scc);
    }
    let t = v32(a + 4u * k);
    if (t & MSB) == 0u && !p.opaque {
        return 0u;
    }
    return finish(p, (t & 0xFFFFFFu) | MSB, 0u, spr, scc);
}

// Point (fx, fy) de la cellule (cx, cy) d'un plan.
fn cell(p: Plane, cx: u32, cy: u32, fy0: u32, fx: u32) -> u32 {
    let depth = depth_of(p.colors);
    let row = depth / 8u;
    if p.bitmap {
        let w = select(512u, 1024u, (p.bmsz & 2u) != 0u);
        let h = 256u << (p.bmsz & 1u);
        let x = (cx * 8u) & (w - 1u);
        let y = (cy * 8u + fy0) & (h - 1u);
        let a = p.map_off * 0x20000u + y * (w / 8u) * row + x / 8u * row;
        return decode(p, a, (p.bmp & 7u) << 4u, (p.bmp & 0x20u) != 0u, (p.bmp & 0x10u) != 0u, false, fx);
    }
    let pw = 1u + (p.plsz & 1u);
    let ph = 1u + (p.plsz >> 1u);
    let px = cx / 64u;
    let py = cy / 64u;
    let n = p.nplanes;
    let i = ((py / ph) % n) * n + (px / pw) % n;
    let m = ((p.map_off << 6u) | ((reg(p.mapreg + (i & 14u)) >> (8u * (i & 1u))) & 0x3Fu)) & ~(pw * ph - 1u);
    let page = m + px % pw + (py % ph) * pw;
    let two = (p.pnc & 0x8000u) == 0u;
    let x = cx & 63u;
    let y = cy & 63u;
    var ix = x;
    var iy = y;
    var side = 64u;
    if p.big {
        ix = x / 2u;
        iy = y / 2u;
        side = 32u;
    }
    let esize = select(2u, 4u, two);
    let a = page * side * side * esize + (iy * side + ix) * esize;
    var ch: u32;
    var pl: u32;
    var hf: bool;
    var vf: bool;
    var spr: bool;
    var scc: bool;
    if two {
        let w = v32(a);
        vf = (w >> 31u) != 0u;
        hf = ((w >> 30u) & 1u) != 0u;
        spr = ((w >> 29u) & 1u) != 0u;
        scc = ((w >> 28u) & 1u) != 0u;
        pl = (w >> 16u) & 0x7Fu;
        ch = w & 0x7FFFu;
    } else {
        let w = v16(a);
        let scn = p.pnc & 0x1Fu;
        spr = (p.pnc & 0x200u) != 0u;
        scc = (p.pnc & 0x100u) != 0u;
        if p.colors == 0u {
            pl = (w >> 12u) | (((p.pnc >> 5u) & 7u) << 4u);
        } else {
            pl = ((w >> 12u) & 7u) << 4u;
        }
        if (p.pnc & 0x4000u) == 0u {
            hf = (w & 0x400u) != 0u;
            vf = (w & 0x800u) != 0u;
            if p.big {
                ch = ((scn & 0x1Cu) << 10u) | ((w & 0x3FFu) << 2u) | (scn & 3u);
            } else {
                ch = (scn << 10u) | (w & 0x3FFu);
            }
        } else {
            hf = false;
            vf = false;
            if p.big {
                ch = ((scn & 0x10u) << 10u) | ((w & 0xFFFu) << 2u) | (scn & 3u);
            } else {
                ch = ((scn & 0x1Cu) << 10u) | (w & 0xFFFu);
            }
        }
    }
    let fy = select(fy0, 7u - fy0, vf);
    if p.big {
        let sx = (x & 1u) ^ u32(hf);
        let sy = (y & 1u) ^ u32(vf);
        ch += (sy * 2u + sx) * (depth / 0x20u);
    }
    return decode(p, ch * 0x20u + fy * row, pl, spr, scc, hf, fx);
}

// Plan défilant n au point x.
fn scrolled(n: u32, p: Plane, xo: u32) -> u32 {
    var y = VY;
    if ((reg(0x22u) >> n) & 1u) != 0u {
        let s = i32(reg(0x22u) >> 12u) + 1;
        y -= y % s;
    }
    var sx: i32;
    var sy: i32;
    var zx = 256;
    var zy = 256;
    if n < 2u {
        let o = 0x70u + 0x10u * n;
        sx = i32(((reg(o) & 0x7FFu) << 8u) | (reg(o + 2u) >> 8u));
        sy = i32(((reg(o + 4u) & 0x7FFu) << 8u) | (reg(o + 6u) >> 8u));
        zx = i32(((reg(o + 8u) & 7u) << 8u) | (reg(o + 10u) >> 8u));
        zy = i32(((reg(o + 12u) & 7u) << 8u) | (reg(o + 14u) >> 8u));
    } else {
        sx = i32((reg(0x90u + 4u * (n - 2u)) & 0x7FFu) << 8u);
        sy = i32((reg(0x92u + 4u * (n - 2u)) & 0x7FFu) << 8u);
    }
    var cells = false;
    var ca = 0u;
    var cs = 4u;
    var gy = sy + y * zy;
    if n < 2u {
        let c = reg(0x9Au) >> (8u * n);
        if (c & 0xEu) != 0u {
            let a = (((reg(0xA0u + 4u * n) & 7u) << 16u) | (reg(0xA2u + 4u * n) & 0xFFFEu)) << 1u;
            let words = ((c >> 1u) & 1u) + ((c >> 2u) & 1u) + ((c >> 3u) & 1u);
            let every = (c >> 4u) & 3u;
            let ln = u32(y) >> every;
            var at = a + ln * words * 4u;
            if (c & 2u) != 0u {
                sx += i32((v32(at) >> 8u) & 0x7FFFFu);
                at += 4u;
            }
            if (c & 4u) != 0u {
                let v = i32((v32(at) >> 8u) & 0x7FFFFu);
                let inside = i32(u32(y) & ((1u << every) - 1u));
                gy = sy + v + inside * zy;
                at += 4u;
            }
            if (c & 8u) != 0u {
                zx = i32((v32(at) >> 8u) & 0x7FFu);
            }
        }
        if (c & 1u) != 0u {
            let a = (((reg(0x9Cu) & 7u) << 16u) | (reg(0x9Eu) & 0xFFFEu)) << 1u;
            let both = (reg(0x9Au) & 0x101u) == 0x101u;
            cells = true;
            ca = a + select(0u, 4u, both && n == 1u);
            cs = select(4u, 8u, both);
        }
    }
    let x = sx + zx * i32(xo);
    let ix = u32(x >> 8u) & 0xFFFFu;
    var iy = u32(gy >> 8u) & 0xFFFFu;
    if cells {
        let col = u32((x >> 8u) - ((sx >> 8u) & ~7)) >> 3u;
        let v = i32((v32(ca + col * cs) >> 8u) & 0x7FFFFu);
        iy = u32((gy + v) >> 8u) & 0xFFFFu;
    }
    return cell(p, ix >> 3u, iy >> 3u, iy & 7u, ix & 7u);
}

// Coefficient de rotation : valeur, transparent, couleur de ligne.
var<private> COEF_T: bool;
var<private> COEF_L: u32;
fn coef_get(a: u32, cram: bool) -> u32 {
    if cram {
        return (cb((a & 0x7FFu) | 0x800u) << 8u) | cb((a & 0x7FFu) | 0x801u);
    }
    return v16(a);
}
fn coef(k: u32, ka: u32) -> i32 {
    let ctl = reg(0xB4u) >> (8u * k);
    let off = ((reg(0xB6u) >> (8u * k)) & 7u) << 16u;
    let n = off + ((ka >> 16u) & 0xFFFFu);
    let cram = (reg(0x0Eu) & 0x8000u) != 0u;
    if (ctl & 2u) != 0u {
        let v = coef_get(n * 2u, cram);
        COEF_T = (v & 0x8000u) != 0u;
        COEF_L = 0u;
        return (bitcast<i32>(v << 17u) >> 17u) << 6u;
    }
    let v = (coef_get(n * 4u, cram) << 16u) | coef_get(n * 4u + 2u, cram);
    COEF_T = (v >> 31u) != 0u;
    COEF_L = (v >> 24u) & 0x7Fu;
    return bitcast<i32>(v << 8u) >> 8u;
}

fn over_pattern(p: Plane, k: u32, x: u32, y: u32) -> u32 {
    let w = reg(0xB8u + 2u * k);
    let depth = depth_of(p.colors);
    let scn = p.pnc & 0x1Fu;
    var pl: u32;
    if p.colors == 0u {
        pl = (w >> 12u) | (((p.pnc >> 5u) & 7u) << 4u);
    } else {
        pl = ((w >> 12u) & 7u) << 4u;
    }
    var ch: u32;
    if p.big {
        ch = ((scn & 0x1Cu) << 10u) | ((w & 0x3FFu) << 2u) | (scn & 3u);
        ch += (((y >> 3u) & 1u) * 2u + ((x >> 3u) & 1u)) * (depth / 0x20u);
    } else {
        ch = (scn << 10u) | (w & 0x3FFu);
    }
    return decode(p, ch * 0x20u + (y & 7u) * depth / 8u, pl, false, false, false, x & 7u);
}

// Point h d'un plan en rotation avec le jeu de paramètres k.
var<private> PT_HID: bool;
var<private> PT_LINE: u32;
fn point(p: Plane, k: u32, h: u32) -> u32 {
    var kx = bitcast<i32>(rot(k, 6u).x);
    var ky = bitcast<i32>(rot(k, 7u).x);
    var xp = rot(k, 4u);
    PT_HID = false;
    PT_LINE = 0u;
    let ctl = reg(0xB4u) >> (8u * k);
    if (ctl & 1u) != 0u {
        let c = coef(k, rot(k, 8u).x + rot(k, 9u).x * h);
        PT_HID = COEF_T;
        if (ctl & 0x10u) != 0u {
            PT_LINE = COEF_L | 0x80u;
        }
        let m = (ctl >> 2u) & 3u;
        if m == 0u {
            kx = c;
            ky = c;
        } else if m == 1u {
            kx = c;
        } else if m == 2u {
            ky = c;
        } else {
            xp = ext(c << 8u);
        }
    }
    if PT_HID {
        return 0u;
    }
    let hi = i32(h);
    let x = add64(sar16(muls(kx, add64(rot(k, 0u), muls(hi, rot(k, 2u))))), xp);
    let y = add64(sar16(muls(ky, add64(rot(k, 1u), muls(hi, rot(k, 3u))))), rot(k, 5u));
    let ix = mid32(x);
    let iy = mid32(y);
    let over = (reg(0x3Au) >> (10u + 4u * k)) & 3u;
    var fw = 512;
    var fh = 256 << (p.bmsz & 1u);
    if !p.bitmap {
        fw = 2048 * (1 + i32(p.plsz & 1u));
        fh = 2048 * (1 + i32(p.plsz >> 1u));
    }
    let outside = ix < 0 || iy < 0 || ix >= fw || iy >= fh;
    if over == 2u && outside {
        return 0u;
    }
    if over == 3u && (ix < 0 || iy < 0 || ix >= 512 || iy >= 512) {
        return 0u;
    }
    if over == 1u && outside && !p.bitmap {
        return over_pattern(p, k, bitcast<u32>(ix), bitcast<u32>(iy));
    }
    let ux = bitcast<u32>(ix) & u32(fw - 1);
    let uy = bitcast<u32>(iy) & u32(fh - 1);
    return cell(p, ux >> 3u, uy >> 3u, uy & 7u, ux & 7u);
}

// --- Sprites : point (x, sous-point sx, sy) de l'image du VDP1 ---

var<private> SP_RATIO: u32;
var<private> SP_WIN: u32;
fn sprite(x: u32, sx: u32, sy: u32) -> u32 {
    SP_RATIO = 0u;
    SP_WIN = 0u;
    let ctl = reg(0xE0u);
    let kind = ctl & 15u;
    let rgb = (ctl & 0x20u) != 0u;
    let window = (ctl & 0x10u) != 0u;
    let k = u.k;
    let y = select(LY, LY * 2u + FIELD, DBL && !DIE);
    let ccen = (reg(0xECu) & 0x40u) != 0u;
    let cond = (ctl >> 12u) & 3u;
    let ccn = (ctl >> 8u) & 7u;
    let cram = ((reg(0xE6u) >> 4u) & 7u) << 8u;
    let tpsd = (reg(0xE2u) & 0x100u) != 0u;
    var v = 0u;
    var byte = false;
    let xs = x * k + sx;
    let gw = u.gw * k;
    if TVM == 1u {
        let col = select(xs * 2u, xs, HIRES) & (1024u * k - 1u);
        v = fbr(((y & 255u) * k + sy) * gw + col) & 0xFFu;
        byte = true;
    } else if TVM == 2u || TVM == 3u {
        let h = i32(select(x, x / 2u, HIRES));
        let fx = mid32(add64(add64(rot(0u, 0u), muls(h, rot(0u, 2u))), rot(0u, 4u)));
        let fy = mid32(add64(add64(rot(0u, 1u), muls(h, rot(0u, 3u))), rot(0u, 5u)));
        if TVM == 2u {
            if fx >= 0 && fx < 512 && fy >= 0 && fy < 256 {
                v = fbr(u32(fy) * k * gw + u32(fx) * k) & 0xFFFFu;
            }
        } else {
            if fx >= 0 && fx < 512 && fy >= 0 && fy < 512 {
                v = fbr(u32(fy) * k * gw + u32(fx) * k) & 0xFFu;
            }
            byte = true;
        }
    } else {
        let col = select(xs, xs / 2u, HIRES);
        v = fbr(((y & 255u) * k + sy) * gw + col) & 0xFFFFu;
    }
    let pr0 = reg(0xF0u) & 7u;
    if rgb && !byte && (v & 0x8000u) != 0u {
        if pr0 == 0u {
            return 0u;
        }
        var cc = ccen;
        if cond == 0u {
            cc = cc && pr0 <= ccn;
        } else if cond == 1u {
            cc = cc && pr0 == ccn;
        } else if cond == 2u {
            cc = cc && pr0 >= ccn;
        }
        SP_RATIO = reg(0x100u) & 31u;
        return rgb15(v) | (pr0 << 24u) | select(0u, CC, cc);
    }
    if v == 0u {
        return 0u;
    }
    // Position et largeur de la priorité, du mélange, largeur de la couleur, bit d'ombre.
    var prs = array<u32, 16>(14u, 13u, 14u, 13u, 13u, 12u, 12u, 12u, 7u, 7u, 6u, 0u, 7u, 7u, 6u, 0u);
    var prn = array<u32, 16>(2u, 3u, 1u, 2u, 2u, 3u, 3u, 3u, 1u, 1u, 2u, 0u, 1u, 1u, 2u, 0u);
    var ccs = array<u32, 16>(11u, 11u, 11u, 11u, 10u, 11u, 10u, 9u, 0u, 6u, 0u, 6u, 0u, 6u, 0u, 6u);
    var ccw = array<u32, 16>(3u, 2u, 3u, 2u, 3u, 1u, 2u, 3u, 0u, 1u, 0u, 2u, 0u, 1u, 0u, 2u);
    var dcn = array<u32, 16>(11u, 11u, 11u, 11u, 10u, 11u, 10u, 9u, 7u, 6u, 6u, 6u, 8u, 8u, 8u, 8u);
    let sd = kind >= 2u && kind <= 7u;
    let dcm = (1u << dcn[kind]) - 1u;
    let shadow_bit = sd && (v & 0x8000u) != 0u;
    if shadow_bit && window {
        SP_WIN = 4u;
    }
    let dc = v & dcm;
    let pi = (v >> prs[kind]) & ((1u << prn[kind]) - 1u);
    let pr = (reg(0xF0u + (pi & 6u)) >> (8u * (pi & 1u))) & 7u;
    let cci = (v >> ccs[kind]) & ((1u << ccw[kind]) - 1u);
    if dc == 0u {
        if shadow_bit && !window && tpsd && pr != 0u {
            return SHADOW | (pr << 24u);
        }
        return 0u;
    }
    if pr == 0u {
        return 0u;
    }
    if dc == dcm - 1u {
        return SHADOW | (pr << 24u);
    }
    let c = color(dc + cram);
    var cc = ccen;
    if cond == 0u {
        cc = cc && pr <= ccn;
    } else if cond == 1u {
        cc = cc && pr == ccn;
    } else if cond == 2u {
        cc = cc && pr >= ccn;
    } else {
        cc = cc && (c & MSB) != 0u;
    }
    var p = (c & 0xFFFFFFu) | (pr << 24u) | select(0u, CC, cc);
    if shadow_bit && !window {
        p = (p & 0xFF000000u) | ((p & 0xFEFEFEu) >> 1u);
    }
    SP_RATIO = (reg(0x100u + (cci & 6u)) >> (8u * (cci & 1u))) & 31u;
    return p;
}

// --- Composition ---

fn back() -> u32 {
    var a = ((reg(0xACu) & 7u) << 16u) | reg(0xAEu);
    if (reg(0xACu) & 0x8000u) != 0u {
        a += u32(VY);
    }
    return rgb15(v16(a << 1u));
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

// Plan en rotation au point x : jeu choisi selon `mode` (0 A, 1 B, 2 coefficient de A, 3 fenêtre).
fn rotated(pa: Plane, pb: Plane, mode: u32, x: u32, win: u32) -> u32 {
    let h = select(x, x / 2u, HIRES);
    var k = 0u;
    if mode == 1u {
        k = 1u;
    } else if mode == 3u {
        k = u32(effect(reg(0xD6u) & 0x8Fu, win));
    }
    var v: u32;
    if k == 0u {
        v = point(pa, 0u, h);
    } else {
        v = point(pb, 1u, h);
    }
    if mode == 2u && PT_HID {
        v = point(pb, 1u, h);
    }
    return v;
}
// Fenêtres (W0, W1) au point où un plan en rotation choisit son jeu de paramètres.
fn rot_win(x: u32) -> u32 {
    return winbits(select(x, x & ~1u, HIRES));
}

@compute @workgroup_size(8, 8)
fn compose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    if gid.y >= u.n {
        return;
    }
    L = u.base + gid.y * 116u;
    let r0 = reg(0u);
    let wsel = r0 & 3u;
    LWD = select(select(320u, 352u, wsel == 1u), select(640u, 704u, wsel == 3u), wsel >= 2u);
    if x >= LWD || x >= u.w {
        return;
    }
    let k = u.k;
    LY = dat[L + 72u];
    let orow = dat[L + 73u];
    let fl = dat[L + 74u];
    DBL = (fl & 1u) != 0u;
    FIELD = (fl >> 1u) & 1u;
    DIE = (fl & 4u) != 0u;
    FBI = (fl >> 3u) & 1u;
    TVM = (fl >> 4u) & 7u;
    VY = i32(select(LY, LY * 2u + FIELD, DBL));
    HIRES = (r0 & 2u) != 0u;
    if (orow + 1u) * k > u.rows {
        return;
    }
    let obase = orow * k * u.stride + x * k;
    if (r0 & 0x8000u) == 0u {
        var c = 0u;
        if (r0 & 0x100u) != 0u {
            c = back();
        }
        for (var sy = 0u; sy < k; sy++) {
            for (var sx = 0u; sx < k; sx++) {
                outb[obase + sy * u.stride + sx] = 0xFF000000u | c;
            }
        }
        return;
    }
    let win01 = winbits(x);
    let on = reg(0x20u);
    let mos = reg(0x22u);
    let ms = ((mos >> 8u) & 15u) + 1u;
    var rows = array<u32, 5>(0u, 0u, 0u, 0u, 0u);
    var act = array<bool, 5>(false, false, false, false, false);
    var lc = 0u;
    // Premier sous-point des sprites : sa fenêtre sert au choix du jeu de rotation.
    let s00 = sprite(x, 0u, 0u);
    let r00 = SP_RATIO;
    let w00 = win01 | SP_WIN;
    if (on & 0x30u) == 0x30u {
        let p = plane_rbg1();
        if p.prio != 0u || p.sfpr != 0u {
            let xm = select(x, x - x % ms, (mos & 1u) != 0u);
            rows[1] = rotated(p, p, 1u, xm, 0u);
            act[1] = true;
        }
    }
    if (on & 0x10u) != 0u {
        let a = plane_rbg0(0u);
        let b = plane_rbg0(1u);
        if a.prio != 0u || a.sfpr != 0u {
            let mode = reg(0xB0u) & 3u;
            let xm = select(x, x - x % ms, (mos & 0x10u) != 0u);
            rows[0] = rotated(a, b, mode, xm, rot_win(xm));
            lc = PT_LINE;
            if xm != x {
                rotated(a, b, mode, x, rot_win(x));
                lc = PT_LINE;
            }
            act[0] = true;
        }
    }
    for (var i = 0u; i < 4u; i++) {
        if ((on >> i) & 1u) == 0u || (i == 0u && (on & 0x20u) != 0u) {
            continue;
        }
        let c0 = (reg(0x28u) >> 4u) & 7u;
        if i == 1u && (on & 1u) != 0u && c0 == 4u {
            continue;
        }
        let p = plane_nbg(i);
        if p.prio == 0u && p.sfpr == 0u {
            continue;
        }
        let xm = select(x, x - x % ms, ((mos >> i) & 1u) != 0u);
        rows[i + 1u] = scrolled(i, p, xm);
        act[i + 1u] = true;
    }
    // Réglages de la composition.
    let bk = back();
    let ccctl = reg(0xECu);
    let add = (ccctl & 0x100u) != 0u;
    let by_second = (ccctl & 0x200u) != 0u;
    let extended = (ccctl & 0x400u) != 0u && !HIRES;
    let sdr = reg(0xE2u);
    var bits = array<u32, 7>(6u, 4u, 0u, 1u, 2u, 3u, 5u);
    var lnc_bits = array<u32, 7>(5u, 4u, 0u, 1u, 2u, 3u, 0u);
    let ra = reg(0x108u);
    let rb = reg(0x10Au);
    var fixed = array<u32, 7>(0u, reg(0x10Cu) & 31u, ra & 31u, (ra >> 8u) & 31u, rb & 31u, (rb >> 8u) & 31u, (reg(0x10Eu) >> 8u) & 31u);
    let lc_ratio = reg(0x10Eu) & 31u;
    let lnc = reg(0xE8u);
    var la = ((reg(0xA8u) & 7u) << 16u) | reg(0xAAu);
    if (reg(0xA8u) & 0x8000u) != 0u {
        la += u32(VY);
    }
    let line_index = v16(la << 1u) & 0x7FFu;
    let line_color = color(line_index) & 0xFFFFFFu;
    let en = reg(0x110u);
    let sel = reg(0x112u);
    let ccwin = reg(0xD6u) >> 8u;
    var wctl = array<u32, 5>(reg(0xD4u), reg(0xD0u), reg(0xD0u) >> 8u, reg(0xD2u), reg(0xD2u) >> 8u);
    for (var sy = 0u; sy < k; sy++) {
        for (var sx = 0u; sx < k; sx++) {
            var s = s00;
            var ratio = r00;
            var win = w00;
            if sx != 0u || sy != 0u {
                s = sprite(x, sx, sy);
                ratio = SP_RATIO;
                win = win01 | SP_WIN;
            }
            s = masked(reg(0xD4u) >> 8u, s, win);
            var top = array<u32, 3>(bk, bk, bk);
            var who = array<u32, 3>(6u, 6u, 6u);
            var pr = array<u32, 3>(0u, 0u, 0u);
            var shadow = 0u;
            if (s & SHADOW) != 0u {
                shadow = (s >> 24u) & 7u;
            } else if s != 0u {
                top[0] = s;
                who[0] = 0u;
                pr[0] = (s >> 24u) & 7u;
            }
            for (var j = 0u; j < 5u; j++) {
                if !act[j] {
                    continue;
                }
                let v = masked(wctl[j], rows[j], win);
                if v == 0u {
                    continue;
                }
                let p = (v >> 24u) & 7u;
                if p > pr[0] {
                    top[2] = top[1];
                    who[2] = who[1];
                    pr[2] = pr[1];
                    top[1] = top[0];
                    who[1] = who[0];
                    pr[1] = pr[0];
                    top[0] = v;
                    who[0] = j + 1u;
                    pr[0] = p;
                } else if p > pr[1] {
                    top[2] = top[1];
                    who[2] = who[1];
                    pr[2] = pr[1];
                    top[1] = v;
                    who[1] = j + 1u;
                    pr[1] = p;
                } else if p > pr[2] {
                    top[2] = v;
                    who[2] = j + 1u;
                    pr[2] = p;
                }
            }
            let v = top[0];
            let kk = who[0];
            var c = v & 0xFFFFFFu;
            if (v & CC) != 0u && kk != 6u && ((ccwin & 0x2Au) == 0u || !effect(ccwin, win)) {
                let sk = who[1];
                var second = top[1] & 0xFFFFFFu;
                var r2 = fixed[sk];
                if sk == 0u {
                    r2 = ratio;
                }
                if ((lnc >> lnc_bits[kk]) & 1u) != 0u {
                    var lcol = line_color;
                    if kk == 1u && (lc & 0x80u) != 0u {
                        lcol = color((line_index & 0x780u) | (lc & 0x7Fu)) & 0xFFFFFFu;
                    }
                    if (ccctl & 0x20u) != 0u && extended {
                        second = blend(lcol, second, 15u);
                    } else {
                        second = lcol;
                    }
                    r2 = lc_ratio;
                } else if extended && sk != 6u && ((ccctl >> bits[sk]) & 1u) != 0u {
                    second = blend(second, top[2] & 0xFFFFFFu, 15u);
                }
                var r1 = fixed[kk];
                if kk == 0u {
                    r1 = ratio;
                }
                if add {
                    c = sum(c, second);
                } else {
                    c = blend(c, second, select(r1, r2, by_second));
                }
            }
            if shadow != 0u && shadow >= pr[0] && kk != 0u && ((sdr >> min(bits[kk], 5u)) & 1u) != 0u {
                c = (c & 0xFEFEFEu) >> 1u;
            }
            if ((en >> bits[kk]) & 1u) != 0u {
                let ob = 0x114u + 6u * ((sel >> bits[kk]) & 1u);
                let o0 = bitcast<i32>(reg(ob) << 23u) >> 23u;
                let o1 = bitcast<i32>(reg(ob + 2u) << 23u) >> 23u;
                let o2 = bitcast<i32>(reg(ob + 4u) << 23u) >> 23u;
                let r = u32(clamp(i32(c & 0xFFu) + o0, 0, 255));
                let g = u32(clamp(i32((c >> 8u) & 0xFFu) + o1, 0, 255));
                let b = u32(clamp(i32((c >> 16u) & 0xFFu) + o2, 0, 255));
                c = r | (g << 8u) | (b << 16u);
            }
            outb[obase + sy * u.stride + sx] = 0xFF000000u | c;
        }
    }
}
