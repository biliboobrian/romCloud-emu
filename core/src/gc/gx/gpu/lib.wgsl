struct U {
    regs: array<vec4<i32>, 4>,
    konst: array<vec4<i32>, 4>,
    refs: vec4<i32>,
    imat: array<vec4<i32>, 6>,
    iscale: vec4<i32>,
    texi: array<vec4<f32>, 8>,
    lodi: array<vec4<i32>, 8>,
    fogf: vec4<f32>,
    fogi: vec4<i32>,
    fogcol: vec4<i32>,
    fogk: array<vec4<i32>, 3>,
}
struct K { w: array<vec4<u32>, 18> }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<uniform> key: K;

fn byte4(v: vec4<f32>) -> vec4<i32> { return vec4<i32>(v * 255.0 + 0.5); }
fn wrap(v: i32, n: i32, mode: i32) -> i32 {
    if mode == 1 { return v & (n - 1); }
    if mode == 2 {
        let k = v & (2 * n - 1);
        return select(k, 2 * n - 1 - k, k >= n);
    }
    return clamp(v, 0, n - 1);
}
fn mix16(a: vec4<i32>, b: vec4<i32>, f: i32) -> vec4<i32> { return (a * (16 - f) + b * f) >> vec4<u32>(4u); }
// Niveau (en seizièmes) d'après l'écart entre pixels voisins, en 1/128 de texel (mantisse linéaire).
fn lodof(dx: vec2<f32>, dy: vec2<f32>, bias: i32) -> i32 {
    let r = max(max(abs(dx.x), abs(dx.y)), max(abs(dy.x), abs(dy.y)));
    return i32(bitcast<u32>(max(r, 1.0)) >> 19u) - 2144 + bias;
}
fn level(lod: i32, unit: i32, mip: u32) -> i32 {
    let mx = i32(u.texi[unit].w) * 16;
    if mx <= 0 || mip == 0u { return 0; }
    let lo = u.lodi[unit].y;
    let l = clamp(clamp(lod, lo, max(u.lodi[unit].z, lo)), 0, mx);
    return min(select(l, (l + 8) & -16, mip == 1u), mx);
}
fn near(t: texture_2d<f32>, st: vec2<i32>, n: i32, unit: i32) -> vec4<i32> {
    let d = vec2<i32>(textureDimensions(t, n));
    let p = ((st >> vec2<u32>(u32(n))) * i32(u.texi[unit].z)) >> vec2<u32>(7u);
    let w = u.lodi[unit].w;
    return byte4(textureLoad(t, vec2<i32>(wrap(p.x, d.x, w & 3), wrap(p.y, d.y, w >> 2u)), n));
}
fn near2(t: texture_2d<f32>, st: vec2<i32>, l: i32, unit: i32) -> vec4<i32> {
    let a = near(t, st, l >> 4u, unit);
    if (l & 15) == 0 { return a; }
    return mix16(a, near(t, st, (l >> 4u) + 1, unit), l & 15);
}
fn bili(t: texture_2d<f32>, st: vec2<i32>, n: i32, unit: i32) -> vec4<i32> {
    let d = vec2<i32>(textureDimensions(t, n));
    let q = (st >> vec2<u32>(u32(n))) * i32(u.texi[unit].z) - 64;
    let p = q >> vec2<u32>(7u);
    let f = q & vec2<i32>(127);
    let w = u.lodi[unit].w;
    let x0 = wrap(p.x, d.x, w & 3);
    let x1 = wrap(p.x + 1, d.x, w & 3);
    let y0 = wrap(p.y, d.y, w >> 2u);
    let y1 = wrap(p.y + 1, d.y, w >> 2u);
    let a = byte4(textureLoad(t, vec2<i32>(x0, y0), n));
    let b = byte4(textureLoad(t, vec2<i32>(x1, y0), n));
    let c = byte4(textureLoad(t, vec2<i32>(x0, y1), n));
    let e = byte4(textureLoad(t, vec2<i32>(x1, y1), n));
    return (a * ((128 - f.x) * (128 - f.y)) + b * (f.x * (128 - f.y)) + c * ((128 - f.x) * f.y) + e * (f.x * f.y)) >> vec4<u32>(14u);
}
fn bili2(t: texture_2d<f32>, st: vec2<i32>, l: i32, unit: i32) -> vec4<i32> {
    let a = bili(t, st, l >> 4u, unit);
    if (l & 15) == 0 { return a; }
    return mix16(a, bili(t, st, (l >> 4u) + 1, unit), l & 15);
}
fn filt(t: texture_2d<f32>, s: sampler, st: vec2<i32>, l: i32, unit: i32) -> vec4<i32> {
    // Tronqué, comme le filtre de la console (la marge rend les texels exacts).
    return vec4<i32>(textureSampleLevel(t, s, vec2<f32>(st) / (u.texi[unit].xy * 128.0), f32(l) * 0.0625) * 255.0 + 0.03);
}
fn wrapf(v: i32, w: u32) -> i32 {
    if w == 0u { return v; }
    if w >= 6u { return 0; }
    return v & ((32768 >> (w - 1u)) - 1);
}
fn shift(v: i32, n: i32) -> i32 { return select(v << (u32(-n) & 31u), v >> (u32(n) & 31u), n >= 0); }
// Décalage des coordonnées par une matrice indirecte (m : 4 bits), coordonnées de base `b`.
fn warp(b: vec2<i32>, v: vec3<i32>, m: u32) -> vec2<i32> {
    let k = i32(m & 3u) - 1;
    let r0 = u.imat[2 * k];
    let r1 = u.imat[2 * k + 1];
    var o: vec2<i32>;
    if (m >> 2u) == 0u {
        o = vec2<i32>(r0.x * v.x + r0.y * v.y + r0.z * v.z, r1.x * v.x + r1.y * v.y + r1.z * v.z) >> vec2<u32>(3u);
    } else {
        let f = select(v.x, v.y, ((m >> 2u) & 1u) == 0u);
        o = (b * f) / 256;
    }
    let sh = 17 - r0.w;
    return vec2<i32>(shift(o.x, sh), shift(o.y, sh));
}
fn quant(c: vec4<i32>, fmt: u32) -> vec4<i32> {
    if fmt == 1u { return (c & vec4<i32>(252)) | (c >> vec4<u32>(6u)); }
    if fmt == 2u {
        let r = (c.r & 248) | ((c.r & 248) >> 5u);
        let g = (c.g & 252) | ((c.g & 252) >> 6u);
        let b = (c.b & 248) | ((c.b & 248) >> 5u);
        return vec4<i32>(r, g, b, 255);
    }
    return vec4<i32>(c.rgb, 255);
}
fn fogmix(c: vec3<i32>, z: i32, x: f32, kind: u32, ortho: bool, range: bool) -> vec3<i32> {
    var ze: f32;
    if ortho {
        ze = u.fogf.x * (f32(z) / 16777215.0);
    } else {
        let d = u.fogi.x - (z >> u32(u.fogi.y));
        ze = u.fogf.x * 16777215.0 / f32(select(d, 1, d == 0));
        if d == 0 { ze = select(1e30, -1e30, u.fogf.x < 0.0); }
    }
    if range {
        let off = abs(x - f32(u.fogi.z)) * 9.0 / 320.0;
        let n = clamp(i32(off), 0, 8);
        let a = f32(u.fogk[n >> 2u][n & 3]) / 256.0;
        let b = f32(u.fogk[(n + 1) >> 2u][(n + 1) & 3]) / 256.0;
        ze = ze * (a + (b - a) * min(off - f32(n), 1.0));
    }
    ze = clamp(ze - u.fogf.y, 0.0, 1.0);
    var v = ze;
    if kind == 4u { v = 1.0 - exp2(-8.0 * ze); }
    else if kind == 5u { v = 1.0 - exp2(-8.0 * ze * ze); }
    else if kind == 6u { v = exp2(-8.0 * (1.0 - ze)); }
    else if kind == 7u { v = exp2(-8.0 * (1.0 - ze) * (1.0 - ze)); }
    let k = i32(v * 256.0);
    return (c * (256 - k) + u.fogcol.rgb * k) >> vec3<u32>(8u);
}
fn atest(f: u32, a: i32, r: i32) -> bool {
    switch f {
        case 0u: { return false; }
        case 1u: { return a < r; }
        case 2u: { return a == r; }
        case 3u: { return a <= r; }
        case 4u: { return a > r; }
        case 5u: { return a != r; }
        case 6u: { return a >= r; }
        default: { return true; }
    }
}
fn logic(op: u32, a: vec4<i32>, b: vec4<i32>) -> vec4<i32> {
    var v: vec4<i32>;
    switch op {
        case 0u: { v = vec4<i32>(0); }
        case 1u: { v = a & b; }
        case 2u: { v = a & ~b; }
        case 3u: { v = a; }
        case 4u: { v = ~a & b; }
        case 5u: { v = b; }
        case 6u: { v = a ^ b; }
        case 7u: { v = a | b; }
        case 8u: { v = ~(a | b); }
        case 9u: { v = ~(a ^ b); }
        case 10u: { v = ~b; }
        case 11u: { v = a | ~b; }
        case 12u: { v = ~a; }
        case 13u: { v = ~a | b; }
        case 14u: { v = ~(a & b); }
        default: { v = vec4<i32>(255); }
    }
    return v & vec4<i32>(255);
}
fn fac(k: u32, s: vec4<i32>, d: vec4<i32>, other: vec4<i32>) -> vec4<i32> {
    var v: vec4<i32>;
    switch k {
        case 0u: { v = vec4<i32>(0); }
        case 1u: { v = vec4<i32>(255); }
        case 2u: { v = other; }
        case 3u: { v = 255 - other; }
        case 4u: { v = vec4<i32>(s.a); }
        case 5u: { v = vec4<i32>(255 - s.a); }
        case 6u: { v = vec4<i32>(d.a); }
        default: { v = vec4<i32>(255 - d.a); }
    }
    return v + (v >> vec4<u32>(7u));
}
