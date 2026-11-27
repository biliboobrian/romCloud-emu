// RDP de la Nintendo 64 sur le processeur graphique : même calcul que le dessin en logiciel (rdp.rs),
// un fil par pixel natif (k × k pixels en résolution interne). Chaque fil parcourt dans l'ordre les
// primitives de sa tuile (8 × 8 pixels natifs) : l'ordre de dessin est gardé sans synchronisation.
//
// Données (mots de 32 bits) : primitives (PW mots), états (SW mots), instantanés de la TMEM (1024 mots,
// octets grand-boutistes), listes des tuiles, et l'arène des images (une valeur au format de la console
// par pixel) avec un bit « dessiné » par pixel.

const PW: u32 = 48u;
const SW: u32 = 180u;
const TILE_BASE: u32 = 44u;
const NONE: u32 = 0xFFFFFFFFu;

struct Params {
    v: array<vec4<u32>, 4>,
}

@group(0) @binding(0) var<storage, read> prims: array<u32>;
@group(0) @binding(1) var<storage, read> states: array<u32>;
@group(0) @binding(2) var<storage, read> tmems: array<u32>;
@group(0) @binding(3) var<storage, read> bins: array<u32>;
@group(0) @binding(4) var<storage, read_write> arena: array<u32>;
@group(0) @binding(5) var<storage, read_write> touched: array<atomic<u32>>;
@group(0) @binding(6) var<uniform> P: Params;
@group(0) @binding(7) var<storage, read_write> io: array<u32>;

// Paramètres : 0 couleur (début), 1 pixels par ligne (fins), 2 couleur sur 32 bits, 3 profondeur (début
// ou NONE), 4 facteur k, 5 largeur native, 6 lignes natives, 7 tuiles par ligne, 8-9 taille de sortie,
// 10-11 ligne et colonne de départ (affichage).
fn par(i: u32) -> u32 {
    return P.v[i / 4u][i % 4u];
}

fn pu(p: u32, i: u32) -> u32 { return prims[p * PW + i]; }
fn pf(p: u32, i: u32) -> f32 { return bitcast<f32>(prims[p * PW + i]); }
fn pi(p: u32, i: u32) -> i32 { return bitcast<i32>(prims[p * PW + i]); }
fn su(s: u32, i: u32) -> u32 { return states[s * SW + i]; }
fn si(s: u32, i: u32) -> i32 { return bitcast<i32>(states[s * SW + i]); }
fn tf(s: u32, tile: u32, f: u32) -> u32 { return states[s * SW + TILE_BASE + tile * 17u + f]; }

// Modes : bas (bits 0-31) et haut (bits 32-55).
fn mlo(s: u32) -> u32 { return su(s, 16u); }
fn mhi(s: u32) -> u32 { return su(s, 17u); }
fn cycle_type(s: u32) -> u32 { return (mhi(s) >> 20u) & 3u; }

// --- TMEM ---

var<private> snap: u32;

fn tb(a: u32) -> u32 {
    let a2 = a & 0xFFFu;
    let w = tmems[snap * 1024u + (a2 >> 2u)];
    return (w >> ((3u - (a2 & 3u)) * 8u)) & 0xFFu;
}

fn from5551(c: u32) -> vec4<i32> {
    let r = (c >> 11u) & 31u;
    let g = (c >> 6u) & 31u;
    let b = (c >> 1u) & 31u;
    return vec4<i32>(i32((r << 3u) | (r >> 2u)), i32((g << 3u) | (g >> 2u)), i32((b << 3u) | (b >> 2u)), select(0, 255, (c & 1u) != 0u));
}

fn to5551(c: vec4<i32>) -> u32 {
    let q = vec4<u32>(clamp(c, vec4<i32>(0), vec4<i32>(255))) >> vec4<u32>(3u);
    return (q.x << 11u) | (q.y << 6u) | (q.z << 1u) | 1u;
}

fn tlut_color(s: u32, idx: u32) -> vec4<i32> {
    let a = (0x800u + idx * 8u) & 0xFFFu;
    let c = (tb(a) << 8u) | tb(a + 1u);
    if ((mhi(s) >> 14u) & 1u) != 0u {
        let i = i32(c >> 8u);
        return vec4<i32>(i, i, i, i32(c & 0xFFu));
    }
    return from5551(c);
}

const K_RGBA16: u32 = 0u;
const K_RGBA32: u32 = 1u;
const K_CI4: u32 = 2u;
const K_CI8: u32 = 3u;
const K_IA4: u32 = 4u;
const K_IA8: u32 = 5u;
const K_IA16: u32 = 6u;
const K_I4: u32 = 7u;
const K_I8: u32 = 8u;

fn texel_kind(s: u32, tile: u32) -> u32 {
    let format = tf(s, tile, 0u);
    let size = tf(s, tile, 1u);
    let tlut_on = ((mhi(s) >> 15u) & 1u) != 0u;
    if format == 0u && size == 2u { return K_RGBA16; }
    if format == 0u && size == 3u { return K_RGBA32; }
    if format == 2u && size == 0u { return K_CI4; }
    if size == 0u && tlut_on { return K_CI4; }
    if format == 2u && size == 1u { return K_CI8; }
    if format == 3u && size == 0u { return K_IA4; }
    if format == 3u && size == 1u { return K_IA8; }
    if format == 3u && size == 2u { return K_IA16; }
    if format == 4u && size == 0u { return K_I4; }
    if (format == 4u && size == 1u) || format == 2u {
        return select(K_I8, K_CI8, tlut_on);
    }
    if size == 1u { return K_I8; }
    return K_RGBA16;
}

fn texel(s: u32, kind: u32, base: u32, line: u32, pal: u32, x: u32, t: u32) -> vec4<i32> {
    // Lignes impaires rangées avec leurs mots de 32 bits échangés.
    let sw = (t & 1u) << 2u;
    let row = base + t * line;
    switch kind {
        case 0u: {
            let o = x * 2u;
            return from5551((tb(row + (o ^ sw)) << 8u) | tb(row + ((o + 1u) ^ sw)));
        }
        case 1u: {
            let a = (row + ((x * 2u) ^ sw)) & 0x7FFu;
            return vec4<i32>(i32(tb(a)), i32(tb(a + 1u)), i32(tb(a | 0x800u)), i32(tb((a | 0x800u) + 1u)));
        }
        case 2u: {
            let b = tb(row + ((x / 2u) ^ sw));
            let idx = select(b & 15u, b >> 4u, (x & 1u) == 0u);
            return tlut_color(s, pal * 16u + idx);
        }
        case 3u: {
            return tlut_color(s, tb(row + (x ^ sw)));
        }
        case 4u: {
            let b = tb(row + ((x / 2u) ^ sw));
            let v = select(b & 15u, b >> 4u, (x & 1u) == 0u);
            let i = min(i32(v >> 1u) * 0x24 + i32(v >> 2u), 255);
            return vec4<i32>(i, i, i, select(0, 255, (v & 1u) != 0u));
        }
        case 5u: {
            let b = tb(row + (x ^ sw));
            let i = i32((b >> 4u) * 17u);
            return vec4<i32>(i, i, i, i32((b & 15u) * 17u));
        }
        case 6u: {
            let o = x * 2u;
            let c = (tb(row + (o ^ sw)) << 8u) | tb(row + ((o + 1u) ^ sw));
            let i = i32(c >> 8u);
            return vec4<i32>(i, i, i, i32(c & 0xFFu));
        }
        case 7u: {
            let b = tb(row + ((x / 2u) ^ sw));
            let v = i32(select(b & 15u, b >> 4u, (x & 1u) == 0u)) * 17;
            return vec4<i32>(v, v, v, v);
        }
        default: {
            let v = i32(tb(row + (x ^ sw)));
            return vec4<i32>(v, v, v, v);
        }
    }
}

fn wrap(v_in: i32, mask: u32, mirror: bool, clmp: bool, maxv: i32) -> i32 {
    var v = v_in;
    if clmp || mask == 0u {
        v = clamp(v, 0, max(maxv, 0));
    }
    if mask != 0u {
        let m = 1 << mask;
        if mirror && (v & m) != 0 {
            v = ~v;
        }
        v = v & (m - 1);
    }
    return v;
}

fn tshift(v: i32, sh: u32) -> i32 {
    if sh == 0u { return v; }
    if sh <= 10u { return v >> sh; }
    return v << (16u - sh);
}

fn tex_sample(s: u32, tile: u32, s_in: i32, t_in: i32) -> vec4<i32> {
    let kind = texel_kind(s, tile);
    let ss = tshift(s_in, tf(s, tile, 12u)) - (i32(tf(s, tile, 13u)) << 3u);
    let tt = tshift(t_in, tf(s, tile, 8u)) - (i32(tf(s, tile, 14u)) << 3u);
    let si_ = ss >> 5u;
    let ti_ = tt >> 5u;
    let max_s = (i32(tf(s, tile, 15u)) - i32(tf(s, tile, 13u))) >> 2u;
    let max_t = (i32(tf(s, tile, 16u)) - i32(tf(s, tile, 14u))) >> 2u;
    let mask_s = tf(s, tile, 11u);
    let ms = tf(s, tile, 10u) != 0u;
    let cs = tf(s, tile, 9u) != 0u;
    let mask_t = tf(s, tile, 7u);
    let mt = tf(s, tile, 6u) != 0u;
    let ct = tf(s, tile, 5u) != 0u;
    let base = tf(s, tile, 3u) * 8u;
    let line = tf(s, tile, 2u) * 8u;
    let pal = tf(s, tile, 4u);
    if ((mhi(s) >> 13u) & 1u) != 0u && cycle_type(s) < 2u {
        let fs = ss & 31;
        let ft = tt & 31;
        let s0 = u32(wrap(si_, mask_s, ms, cs, max_s));
        let s1 = u32(wrap(si_ + 1, mask_s, ms, cs, max_s));
        let t0 = u32(wrap(ti_, mask_t, mt, ct, max_t));
        let t1 = u32(wrap(ti_ + 1, mask_t, mt, ct, max_t));
        let a = texel(s, kind, base, line, pal, s0, t0);
        let b = texel(s, kind, base, line, pal, s1, t0);
        let c = texel(s, kind, base, line, pal, s0, t1);
        let d = texel(s, kind, base, line, pal, s1, t1);
        let top = a * (32 - fs) + b * fs;
        let bot = c * (32 - fs) + d * fs;
        return (top * (32 - ft) + bot * ft) >> vec4<u32>(10u);
    }
    return texel(s, kind, base, line, pal, u32(wrap(si_, mask_s, ms, cs, max_s)), u32(wrap(ti_, mask_t, mt, ct, max_t)));
}

// --- Combineur et mélangeur ---

fn sc(s: u32, i: u32) -> vec4<i32> {
    return vec4<i32>(si(s, i), si(s, i + 1u), si(s, i + 2u), si(s, i + 3u));
}

fn common_in(s: u32, i: u32, combined: vec4<i32>, shade: vec4<i32>, t0: vec4<i32>, t1: vec4<i32>, ok: ptr<function, bool>) -> vec4<i32> {
    *ok = true;
    switch i {
        case 0u: { return combined; }
        case 1u: { return t0; }
        case 2u: { return t1; }
        case 3u: { return sc(s, 20u); }
        case 4u: { return shade; }
        case 5u: { return sc(s, 24u); }
        default: {
            *ok = false;
            return vec4<i32>(0);
        }
    }
}

fn alpha_in(s: u32, i: u32, combined: vec4<i32>, shade: vec4<i32>, t0: vec4<i32>, t1: vec4<i32>) -> i32 {
    switch i {
        case 0u: { return combined.w; }
        case 1u: { return t0.w; }
        case 2u: { return t1.w; }
        case 3u: { return si(s, 23u); }
        case 4u: { return shade.w; }
        case 5u: { return si(s, 27u); }
        case 6u: { return 255; }
        default: { return 0; }
    }
}

fn combine(s: u32, cycle: u32, combined: vec4<i32>, shade: vec4<i32>, t0: vec4<i32>, t1: vec4<i32>) -> vec4<i32> {
    let o = cycle * 8u;
    let sa_r = su(s, o);
    let sb_r = su(s, o + 1u);
    let mul_r = su(s, o + 2u);
    let add_r = su(s, o + 3u);
    let sa_a = su(s, o + 4u);
    let sb_a = su(s, o + 5u);
    let mul_a = su(s, o + 6u);
    let add_a = su(s, o + 7u);
    var ok: bool;
    var a = vec4<i32>(0);
    if sa_r == 6u {
        a = vec4<i32>(255);
    } else if sa_r != 7u {
        a = common_in(s, sa_r, combined, shade, t0, t1, &ok);
    }
    let b = common_in(s, sb_r, combined, shade, t0, t1, &ok);
    var m = vec4<i32>(0);
    switch mul_r {
        case 7u: { m = vec4<i32>(combined.w); }
        case 8u: { m = vec4<i32>(t0.w); }
        case 9u: { m = vec4<i32>(t1.w); }
        case 10u: { m = vec4<i32>(si(s, 23u)); }
        case 11u: { m = vec4<i32>(shade.w); }
        case 12u: { m = vec4<i32>(si(s, 27u)); }
        case 13u: { m = vec4<i32>(255); }
        case 14u: { m = vec4<i32>(si(s, 19u)); }
        default: { m = common_in(s, mul_r, combined, shade, t0, t1, &ok); }
    }
    var d = vec4<i32>(0);
    if add_r == 6u {
        d = vec4<i32>(255);
    } else if add_r != 7u {
        d = common_in(s, add_r, combined, shade, t0, t1, &ok);
    }
    var am = 0;
    switch mul_a {
        case 0u: { am = 255; }
        case 6u: { am = si(s, 19u); }
        case 7u: { am = 0; }
        default: { am = alpha_in(s, mul_a, combined, shade, t0, t1); }
    }
    let mm = m + (m >> vec4<u32>(7u));
    var out = (((a - b) * mm) >> vec4<u32>(8u)) + d;
    let amm = am + (am >> 7u);
    out.w = (((alpha_in(s, sa_a, combined, shade, t0, t1) - alpha_in(s, sb_a, combined, shade, t0, t1)) * amm) >> 8u) + alpha_in(s, add_a, combined, shade, t0, t1);
    return clamp(out, vec4<i32>(0), vec4<i32>(255));
}

fn blend_col(s: u32, sel: u32, pix: vec4<i32>, mem: vec4<i32>) -> vec4<i32> {
    switch sel {
        case 0u: { return pix; }
        case 1u: { return mem; }
        case 2u: { return sc(s, 32u); }
        default: { return sc(s, 28u); }
    }
}

fn blend_pixel(s: u32, cycle: u32, pix: vec4<i32>, mem: vec4<i32>, shade_a: i32) -> vec4<i32> {
    let m = mlo(s);
    let sh = select(2u, 0u, cycle == 0u);
    let p_sel = (m >> (30u - sh)) & 3u;
    let a_sel = (m >> (26u - sh)) & 3u;
    let m_sel = (m >> (22u - sh)) & 3u;
    let b_sel = (m >> (18u - sh)) & 3u;
    var a = 0;
    switch a_sel {
        case 0u: { a = pix.w; }
        case 1u: { a = si(s, 31u); }
        case 2u: { a = shade_a; }
        default: { a = 0; }
    }
    var b = 0;
    switch b_sel {
        case 0u: { b = 255 - a; }
        case 1u: { b = mem.w; }
        case 2u: { b = 255; }
        default: { b = 0; }
    }
    let p = blend_col(s, p_sel, pix, mem);
    let mc = blend_col(s, m_sel, pix, mem);
    if b == 0 && a != 0 {
        return vec4<i32>(p.xyz, pix.w);
    }
    if a == 0 && b != 0 {
        return vec4<i32>(mc.xyz, pix.w);
    }
    let sum = max(a + b, 1);
    let inv = 65536 / sum;
    let o = clamp(((p * a + mc * b) * inv) >> vec4<u32>(16u), vec4<i32>(0), vec4<i32>(255));
    return vec4<i32>(o.xyz, pix.w);
}

fn blend_reads_mem(s: u32, cycle: u32) -> bool {
    let m = mlo(s);
    let sh = select(2u, 0u, cycle == 0u);
    return ((m >> (30u - sh)) & 3u) == 1u || ((m >> (22u - sh)) & 3u) == 1u || ((m >> (18u - sh)) & 3u) == 1u;
}

// --- Pixel en cours (valeurs au format de la console) ---

var<private> col: u32;
var<private> zv: u32;
var<private> ctouch: bool;
var<private> ztouch: bool;
var<private> has_z: bool;

fn bpp32() -> bool { return par(2u) != 0u; }

fn read_color() -> vec4<i32> {
    if bpp32() {
        return vec4<i32>(i32(col >> 24u), i32((col >> 16u) & 0xFFu), i32((col >> 8u) & 0xFFu), i32(col & 0xFFu));
    }
    return from5551(col);
}

fn write_color(c: vec4<i32>) {
    if bpp32() {
        let q = vec4<u32>(clamp(c, vec4<i32>(0), vec4<i32>(255)));
        col = (q.x << 24u) | (q.y << 16u) | (q.z << 8u) | q.w;
    } else {
        col = to5551(c);
    }
    ctouch = true;
}

fn z_test(s: u32, z: u32) -> bool {
    let m = mlo(s);
    let compare = (m & (1u << 4u)) != 0u;
    let update = (m & (1u << 5u)) != 0u;
    if !compare && !update {
        return true;
    }
    if !has_z {
        return true;
    }
    let old = zv & 0xFFFFu;
    let zz = min(z >> 2u, 0xFFFFu);
    if compare {
        let mode = (m >> 10u) & 3u;
        var zok = zz <= old;
        if mode == 3u {
            zok = zz <= old + 64u && zz + 64u >= old;
        }
        if !zok {
            return false;
        }
    }
    if update {
        zv = zz;
        ztouch = true;
    }
    return true;
}

fn shade_pixel(s: u32, shade: vec4<i32>, t0: vec4<i32>, t1: vec4<i32>, z_in: u32) {
    let two = cycle_type(s) == 1u;
    var c = combine(s, 0u, vec4<i32>(0), shade, t0, t1);
    if two {
        c = combine(s, 1u, c, shade, t0, t1);
    }
    let m = mlo(s);
    let blend_a = si(s, 35u);
    if ((m & 1u) != 0u && c.w < max(blend_a, 1) && c.w == 0) || ((m & 1u) != 0u && c.w < blend_a) {
        return;
    }
    if (m & (1u << 13u)) != 0u && (m & (1u << 14u)) == 0u && (c.w >> 5u) == 0 {
        return;
    }
    var z = z_in;
    if (m & (1u << 2u)) != 0u {
        z = su(s, 18u) << 3u;
    }
    if !z_test(s, z) {
        return;
    }
    let force_blend = (m & (1u << 14u)) != 0u;
    var out = c;
    if force_blend {
        let mem = read_color();
        let b = blend_pixel(s, 0u, c, mem, shade.w);
        out = b;
        if two {
            out = blend_pixel(s, 1u, b, mem, shade.w);
        }
    } else {
        let p_sel = (m >> 30u) & 3u;
        if two {
            var mem = vec4<i32>(0);
            if blend_reads_mem(s, 0u) || ((m >> 28u) & 3u) == 1u {
                mem = read_color();
            }
            let b = blend_pixel(s, 0u, c, mem, shade.w);
            switch (m >> 28u) & 3u {
                case 0u: { out = b; }
                case 1u: { out = mem; }
                case 2u: { out = vec4<i32>(sc(s, 32u).xyz, b.w); }
                default: { out = vec4<i32>(sc(s, 28u).xyz, b.w); }
            }
        } else if p_sel == 3u {
            var mem = vec4<i32>(0);
            if blend_reads_mem(s, 0u) {
                mem = read_color();
            }
            out = blend_pixel(s, 0u, c, mem, shade.w);
        }
    }
    write_color(out);
}

fn tex_use(s: u32) -> vec2<bool> {
    let n = select(1u, 2u, cycle_type(s) == 1u);
    var t0 = false;
    var t1 = false;
    for (var c = 0u; c < n; c++) {
        for (var k = 0u; k < 4u; k++) {
            let v = su(s, c * 8u + k);
            t0 = t0 || v == 1u || (k == 2u && v == 8u);
            t1 = t1 || v == 2u || (k == 2u && v == 9u);
        }
        for (var k = 4u; k < 8u; k++) {
            let v = su(s, c * 8u + k);
            t0 = t0 || v == 1u;
            t1 = t1 || v == 2u;
        }
    }
    return vec2<bool>(t0, t1);
}

fn in_scissor(s: u32, x: i32, y: i32, k: i32) -> bool {
    let xh = si(s, 40u);
    let yh = si(s, 41u);
    let xl = si(s, 42u);
    let yl = si(s, 43u);
    return x >= ((xh * k) >> 2u) && x < ((xl * k) >> 2u) && y >= ((yh * k) >> 2u) && y < ((yl * k) >> 2u) && u32(x) < su(s, 38u) * u32(k);
}

// Attribut i (0-3 couleur, 4-6 s t w, 7 z) : (valeur, pente en x, pente le long du bord).
fn attr(p: u32, i: u32, dx: f32, dy: f32) -> f32 {
    let o = 14u + i * 3u;
    return pf(p, o) + pf(p, o + 2u) * dy + pf(p, o + 1u) * dx;
}

// Coordonnée de texture du pixel natif qui contient le pixel de la surface (rectangles en 2D tels que
// sur la console).
fn step_tex(d: i32, n: i32, k: i32) -> i32 {
    let nn = select((n - k + 1) / k, n / k, n >= 0);
    return (d * nn) >> 5u;
}

// Une primitive appliquée au pixel (x, y) de la surface.
fn prim(p: u32, x: i32, y: i32, k: i32) {
    let kind = pu(p, 0u);
    let flags = pu(p, 1u);
    let s = pu(p, 2u);
    snap = pu(p, 3u);
    if !in_scissor(s, x, y, k) {
        return;
    }
    if kind == 0u {
        // Triangle.
        let kf = f32(k);
        let yh = pf(p, 4u);
        let ym = pf(p, 5u);
        let yl = pf(p, 6u);
        let y_top = pf(p, 7u);
        let yc = (f32(y) + 0.5) / kf;
        if yc < yh || yc >= yl {
            return;
        }
        let xh = pf(p, 8u);
        let dxhdy = pf(p, 9u);
        let dyc = yc - y_top;
        let x_major = xh + dxhdy * dyc;
        var x_minor = pf(p, 12u) + pf(p, 13u) * (yc - ym);
        if yc < ym {
            x_minor = pf(p, 10u) + pf(p, 11u) * dyc;
        }
        let lft = (flags & 8u) != 0u;
        let left = select(x_minor, x_major, lft);
        let right = select(x_major, x_minor, lft);
        if right <= left {
            return;
        }
        let xs = i32(ceil(left * kf - 0.5));
        let xe = i32(ceil(right * kf - 0.5));
        if x < xs || x >= xe {
            return;
        }
        let dy = f32(y) / kf - y_top;
        let dx = f32(x) / kf - (xh + dxhdy * dy);
        var shade = vec4<i32>(0);
        if (flags & 1u) != 0u {
            shade = clamp(vec4<i32>(i32(attr(p, 0u, dx, dy)), i32(attr(p, 1u, dx, dy)), i32(attr(p, 2u, dx, dy)), i32(attr(p, 3u, dx, dy))), vec4<i32>(0), vec4<i32>(255));
        }
        var t0 = vec4<i32>(0);
        var t1 = vec4<i32>(0);
        if (flags & 2u) != 0u {
            var ts = attr(p, 4u, dx, dy);
            var tt = attr(p, 5u, dx, dy);
            let tw = attr(p, 6u, dx, dy);
            if ((mhi(s) >> 19u) & 1u) != 0u && abs(tw) > 1e-6 {
                ts = ts / tw * 32768.0;
                tt = tt / tw * 32768.0;
            }
            let tile = (flags >> 8u) & 7u;
            let use_t = tex_use(s);
            if use_t.x {
                t0 = tex_sample(s, tile, i32(ts), i32(tt));
            }
            if use_t.y {
                t1 = tex_sample(s, (tile + 1u) & 7u, i32(ts), i32(tt));
            }
        }
        var z = 0u;
        if (flags & 4u) != 0u {
            z = min(u32(max(attr(p, 7u, dx, dy) * 8.0, 0.0)), 0x3FFFFu);
        }
        shade_pixel(s, shade, t0, t1, z);
        return;
    }
    // Rectangles : bornes en pixels de la surface.
    let x0 = pi(p, 38u);
    let y0 = pi(p, 39u);
    let x1 = pi(p, 40u);
    let y1 = pi(p, 41u);
    if x < x0 || x >= x1 || y < y0 || y >= y1 {
        return;
    }
    if kind == 2u {
        // Remplissage.
        if cycle_type(s) == 3u {
            let fc = su(s, 36u);
            if bpp32() {
                col = fc;
            } else if ((x / k) & 1) == 0 {
                col = fc >> 16u;
            } else {
                col = fc & 0xFFFFu;
            }
            ctouch = true;
        } else {
            shade_pixel(s, vec4<i32>(0), vec4<i32>(0), vec4<i32>(0), su(s, 18u) << 3u);
        }
        return;
    }
    // Rectangle texturé.
    let s0 = pi(p, 42u);
    let t0_ = pi(p, 43u);
    let dsdx = pi(p, 44u);
    let dtdy = pi(p, 45u);
    let dx = x - x0;
    let dy = y - y0;
    var ts = s0 + step_tex(dsdx, dx, k);
    var tt = t0_ + step_tex(dtdy, dy, k);
    if (flags & 16u) != 0u {
        ts = s0 + step_tex(dsdx, dy, k);
        tt = t0_ + step_tex(dtdy, dx, k);
    }
    let tile = (flags >> 8u) & 7u;
    let tex0 = tex_sample(s, tile, ts, tt);
    if cycle_type(s) == 2u {
        if (mlo(s) & 1u) != 0u && tex0.w == 0 {
            return;
        }
        write_color(tex0);
        return;
    }
    var tex1 = vec4<i32>(0);
    if tex_use(s).y {
        tex1 = tex_sample(s, (tile + 1u) & 7u, ts, tt);
    }
    shade_pixel(s, vec4<i32>(0), tex0, tex1, su(s, 18u) << 3u);
}

fn mark(i: u32) {
    atomicOr(&touched[i >> 5u], 1u << (i & 31u));
}

@compute @workgroup_size(8, 8)
fn raster(@builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let w = par(5u);
    let rows = par(6u);
    if g.x >= w || g.y >= rows {
        return;
    }
    let tile = wg.y * par(7u) + wg.x;
    let start = bins[tile];
    let end = bins[tile + 1u];
    if start == end {
        return;
    }
    let k = par(4u);
    let stride = par(1u);
    let coff = par(0u);
    let zoff = par(3u);
    has_z = zoff != NONE;
    for (var sy = 0u; sy < k; sy++) {
        for (var sx = 0u; sx < k; sx++) {
            let x = g.x * k + sx;
            let y = g.y * k + sy;
            let ci = coff + y * stride + x;
            col = arena[ci];
            ctouch = false;
            ztouch = false;
            var zi = 0u;
            if has_z {
                zi = zoff + y * stride + x;
                zv = arena[zi];
            }
            for (var e = start; e < end; e++) {
                prim(bins[e], i32(x), i32(y), i32(k));
            }
            if ctouch {
                arena[ci] = col;
                mark(ci);
            }
            if ztouch {
                arena[zi] = zv;
                mark(zi);
            }
        }
    }
}

// Image native tirée de la haute résolution : pour chaque pixel natif dont un des k × k pixels a été
// dessiné, la valeur du premier et un drapeau ; les bits « dessiné » sont effacés.
@compute @workgroup_size(64)
fn resolve(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = par(5u);
    let i = g.x + g.y * par(12u);
    if i >= w * par(6u) {
        return;
    }
    let nx = i % w;
    let ny = i / w;
    let k = par(4u);
    let stride = par(1u);
    let off = par(0u);
    var hit = false;
    for (var sy = 0u; sy < k; sy++) {
        for (var sx = 0u; sx < k; sx++) {
            let b = off + (ny * k + sy) * stride + nx * k + sx;
            let bit = 1u << (b & 31u);
            if (atomicLoad(&touched[b >> 5u]) & bit) != 0u {
                hit = true;
                atomicAnd(&touched[b >> 5u], ~bit);
            }
        }
    }
    io[2u * i] = arena[off + ny * k * stride + nx * k];
    io[2u * i + 1u] = select(0u, 1u, hit);
}

// Pixels natifs changés par le processeur reportés en haute résolution (blocs k × k).
@compute @workgroup_size(64)
fn upload(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = par(5u);
    let i = g.x + g.y * par(12u);
    if i >= w * par(6u) || io[2u * i + 1u] == 0u {
        return;
    }
    let nx = i % w;
    let ny = i / w;
    let k = par(4u);
    let stride = par(1u);
    let off = par(0u);
    let v = io[2u * i];
    for (var sy = 0u; sy < k; sy++) {
        for (var sx = 0u; sx < k; sx++) {
            arena[off + (ny * k + sy) * stride + nx * k + sx] = v;
        }
    }
}

// Image affichée : pixels fins convertis en couleurs (0xAABBGGRR).
@compute @workgroup_size(64)
fn present(@builtin(global_invocation_id) g: vec3<u32>) {
    let ow = par(8u);
    let i = g.x + g.y * par(12u);
    if i >= ow * par(9u) {
        return;
    }
    let x = i % ow;
    let y = i / ow;
    let k = par(4u);
    let stride = par(1u);
    let c = arena[par(0u) + (par(10u) * k + y) * stride + par(11u) * k + x];
    var r = 0u;
    var gg = 0u;
    var b = 0u;
    if bpp32() {
        r = c >> 24u;
        gg = (c >> 16u) & 0xFFu;
        b = (c >> 8u) & 0xFFu;
    } else {
        let c5 = from5551(c);
        r = u32(c5.x);
        gg = u32(c5.y);
        b = u32(c5.z);
    }
    io[i] = 0xFF000000u | (b << 16u) | (gg << 8u) | r;
}
