// Programme général : combineurs lus dans `key` (mêmes calculs que `tev::reference`).
var<private> r: array<vec4<i32>, 4>;
fn swz(v: vec4<i32>, s: u32) -> vec4<i32> { return vec4<i32>(v[s & 3u], v[(s >> 2u) & 3u], v[(s >> 4u) & 3u], v[(s >> 6u) & 3u]); }
fn cin(x: u32, tex: vec4<i32>, ras: vec4<i32>, kc: vec3<i32>) -> vec3<i32> {
    if x < 8u {
        let v = r[x >> 1u];
        if (x & 1u) != 0u { return v.aaa; }
        return v.rgb;
    }
    switch x {
        case 8u: { return tex.rgb; }
        case 9u: { return tex.aaa; }
        case 10u: { return ras.rgb; }
        case 11u: { return ras.aaa; }
        case 12u: { return vec3<i32>(255); }
        case 13u: { return vec3<i32>(128); }
        case 14u: { return kc; }
        default: { return vec3<i32>(0); }
    }
}
fn ain(x: u32, tex: vec4<i32>, ras: vec4<i32>, ka: i32) -> i32 {
    if x < 4u { return r[x].a; }
    switch x {
        case 4u: { return tex.a; }
        case 5u: { return ras.a; }
        case 6u: { return ka; }
        default: { return 0; }
    }
}
fn combine(e: u32, a: vec4<i32>, b: vec4<i32>, c: vec4<i32>, d: vec4<i32>) -> vec4<i32> {
    let bs = (e >> 16u) & 3u;
    let bias = select(select(0, 128, bs == 1u), -128, bs == 2u);
    let sub = ((e >> 18u) & 1u) != 0u;
    let sc = (e >> 20u) & 3u;
    let sh = vec4<u32>(select(sc, 0u, sc == 3u));
    var t = (a * 256 + (b - a) * (c + (c >> vec4<u32>(7u)))) << sh;
    t = (t + select(select(128, 127, sub), 0, sc == 3u)) >> vec4<u32>(8u);
    let v = ((d + bias) << sh) + select(t, -t, sub);
    return select(v, v >> vec4<u32>(1u), sc == 3u);
}
fn lim(e: u32, v: vec4<i32>) -> vec4<i32> {
    if ((e >> 19u) & 1u) != 0u { return clamp(v, vec4<i32>(0), vec4<i32>(255)); }
    return clamp(v, vec4<i32>(-1024), vec4<i32>(1023));
}
fn wide(m: u32, v: vec4<i32>) -> i32 {
    if m == 0u { return v.r; }
    if m == 1u { return (v.g << 8u) | v.r; }
    return (v.b << 16u) | (v.g << 8u) | v.r;
}
fn frac(s: u32) -> i32 {
    switch s {
        case 0u: { return 255; }
        case 1u: { return 223; }
        case 2u: { return 191; }
        case 3u: { return 159; }
        case 4u: { return 128; }
        case 5u: { return 96; }
        case 6u: { return 64; }
        default: { return 32; }
    }
}
fn tev(w: vec4<u32>, texel: vec4<i32>, bump: i32, c0: vec4<i32>, c1: vec4<i32>) {
    let chan = w.z & 7u;
    let sk = (w.z >> 3u) & 31u;
    let sa = (w.z >> 8u) & 31u;
    var ras = vec4<i32>(0);
    if chan == 0u { ras = swz(c0, w.z >> 20u); }
    else if chan == 1u { ras = swz(c1, w.z >> 20u); }
    else if chan == 5u { ras = vec4<i32>(bump); }
    else if chan == 6u { ras = vec4<i32>(bump | (bump >> 5u)); }
    let tex = swz(texel, w.w >> 21u);
    var kc = vec3<i32>(0);
    if sk < 8u { kc = vec3<i32>(frac(sk)); }
    else if sk >= 16u { kc = vec3<i32>(u.konst[sk & 3u][(sk - 16u) >> 2u]); }
    else if sk >= 12u { kc = u.konst[sk - 12u].rgb; }
    var ka = 0;
    if sa < 8u { ka = frac(sa); }
    else if sa >= 16u { ka = u.konst[sa & 3u][(sa - 16u) >> 2u]; }
    let ce = w.x;
    let ae = w.y;
    let m = vec4<i32>(255);
    let a = vec4<i32>(cin((ce >> 12u) & 15u, tex, ras, kc), ain((ae >> 13u) & 7u, tex, ras, ka)) & m;
    let b = vec4<i32>(cin((ce >> 8u) & 15u, tex, ras, kc), ain((ae >> 10u) & 7u, tex, ras, ka)) & m;
    let c = vec4<i32>(cin((ce >> 4u) & 15u, tex, ras, kc), ain((ae >> 7u) & 7u, tex, ras, ka)) & m;
    let d = vec4<i32>(cin(ce & 15u, tex, ras, kc), ain((ae >> 4u) & 7u, tex, ras, ka));
    var vc: vec4<i32>;
    if ((ce >> 16u) & 3u) == 3u {
        let md = (ce >> 20u) & 3u;
        let eq = ((ce >> 18u) & 1u) != 0u;
        var t: vec4<bool>;
        if md == 3u { t = select(a > b, a == b, vec4<bool>(eq)); }
        else { t = vec4<bool>(select(wide(md, a) > wide(md, b), wide(md, a) == wide(md, b), eq)); }
        vc = d + select(vec4<i32>(0), c, t);
    } else {
        vc = combine(ce, a, b, c, d);
    }
    vc = lim(ce, vc);
    var va: vec4<i32>;
    if ((ae >> 16u) & 3u) == 3u {
        let md = (ae >> 20u) & 3u;
        let eq = ((ae >> 18u) & 1u) != 0u;
        var t: bool;
        if md == 3u { t = select(a.a > b.a, a.a == b.a, eq); }
        else { t = select(wide(md, a) > wide(md, b), wide(md, a) == wide(md, b), eq); }
        va = d + select(vec4<i32>(0), c, vec4<bool>(t));
    } else {
        va = combine(ae, a, b, c, d);
    }
    va = lim(ae, va);
    let cd = (ce >> 22u) & 3u;
    r[cd] = vec4<i32>(vc.rgb, r[cd].a);
    let ad = (ae >> 22u) & 3u;
    r[ad] = vec4<i32>(r[ad].rgb, va.a);
}
