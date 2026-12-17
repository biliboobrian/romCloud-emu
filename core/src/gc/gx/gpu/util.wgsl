// Copies de l'EFB, effacements, affichage, relectures.
struct P { a: vec4<u32>, b: vec4<u32>, c: vec4<u32>, d: vec4<u32> }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var col: texture_2d<f32>;
@group(0) @binding(2) var dep: texture_depth_2d;

// Réglages figés (versions réduites des copies) : format et drapeaux ; affichage sans gamma
// (1 : une ligne, 2 : filtre de trois lignes). Par défaut, lus dans `p`.
const ANY: u32 = 0xFFFFFFFFu;
override FORMAT: u32 = ANY;
override FLAGS: u32 = ANY;
override SHOW: u32 = 0u;
fn flags() -> u32 {
    if FLAGS != ANY { return FLAGS; }
    return p.b.y;
}
fn format() -> u32 {
    if FORMAT != ANY { return FORMAT; }
    return p.b.x;
}

@vertex fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((i << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(i & 2u) * 2.0, 0.0, 1.0);
}
fn bytes(v: vec4<f32>) -> vec4<i32> { return vec4<i32>(v * 255.0 + 0.5); }

// Rectangles de couleur (effacements, écritures du processeur).
struct Q { @builtin(position) pos: vec4<f32>, @location(0) c: vec4<f32> }
@vertex fn vs_quad(@location(0) v: vec3<f32>, @location(1) c: vec4<f32>) -> Q {
    return Q(vec4<f32>(v.x / 320.0 - 1.0, 1.0 - v.y / 264.0, v.z, 1.0), c);
}
@fragment fn fs_quad(i: Q) -> @location(0) vec4<f32> { return i.c; }

// Image agrandie ou réduite (changement de taille) : a = largeur et hauteur de la source, de la destination.
struct CZ { @location(0) c: vec4<f32>, @builtin(frag_depth) z: f32 }
@fragment fn fs_blit(@builtin(position) pos: vec4<f32>) -> CZ {
    let s = vec2<u32>(pos.xy * vec2<f32>(p.a.xy) / vec2<f32>(p.a.zw));
    let d = textureDimensions(col);
    if s.x >= d.x || s.y >= d.y { return CZ(unpack4x8unorm(p.b.x), f32(p.b.y) / 16777216.0); }
    return CZ(textureLoad(col, s, 0), textureLoad(dep, s, 0));
}

fn yuv(c: vec3<i32>) -> vec3<i32> {
    let y = ((263 * c.r + 516 * c.g + 100 * c.b + 512) >> 10u) + 16;
    let u = ((-152 * c.r - 297 * c.g + 450 * c.b + 512) >> 10u) + 128;
    let v = ((450 * c.r - 377 * c.g - 73 * c.b + 512) >> 10u) + 128;
    return clamp(vec3<i32>(y, u, v), vec3<i32>(0), vec3<i32>(255));
}

// Pixel de l'EFB (couleur ou profondeur), bornes : a.zw ; hors de la partie allouée : valeur d'effacement.
fn raw(x: u32, y: u32) -> vec4<i32> {
    let q = min(vec2<u32>(x, y), p.a.zw);
    let d = textureDimensions(col);
    let out = q.x >= d.x || q.y >= d.y;
    if (flags() & 4u) != 0u {
        var z = p.b.w;
        if !out { z = min(u32(textureLoad(dep, q, 0) * 16777216.0), 0xFFFFFFu); }
        return vec4<i32>(i32(z >> 16u), i32((z >> 8u) & 255u), i32(z & 255u), 255);
    }
    if out { return bytes(unpack4x8unorm(p.b.z)); }
    let c = bytes(textureLoad(col, q, 0));
    // Précision du format de l'EFB (le mélange matériel garde 8 bits).
    let f = (flags() >> 4u) & 3u;
    if f == 1u { return (c & vec4<i32>(252)) | (c >> vec4<u32>(6u)); }
    if f == 2u { return vec4<i32>((c.r & 248) | (c.r >> 5u), (c.g & 252) | (c.g >> 6u), (c.b & 248) | (c.b >> 5u), 255); }
    return c;
}
// Copie vers une texture : a = origine, bornes ; b = format, drapeaux (moitié, luminance, profondeur, alpha lu ; bits 4
// et 5 : format de l'EFB), valeurs d'effacement.
@fragment fn fs_copy(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let o = vec2<u32>(pos.xy);
    var c: vec4<i32>;
    if (flags() & 1u) == 0u {
        c = raw(p.a.x + o.x, p.a.y + o.y);
    } else {
        let x = p.a.x + 2u * o.x;
        let y = p.a.y + 2u * o.y;
        c = raw(x, y);
        if (flags() & 4u) == 0u { c = (c + raw(x + 1u, y) + raw(x, y + 1u) + raw(x + 1u, y + 1u)) >> vec4<u32>(2u); }
    }
    if (flags() & 4u) == 0u && (flags() & 8u) == 0u { c.a = 255; }
    if (flags() & 2u) != 0u { let l = yuv(c.rgb).x; c = vec4<i32>(l, l, l, c.a); }
    let z = (flags() & 4u) != 0u;
    var v: vec4<i32>;
    switch format() {
        case 0u: { v = vec4<i32>((c.r >> 4u) * 17); }
        case 1u, 8u: { v = vec4<i32>(c.r); }
        case 2u: { let i = (c.r >> 4u) * 17; v = vec4<i32>(i, i, i, (c.a >> 4u) * 17); }
        case 3u: { if z { v = vec4<i32>(c.g, c.g, c.g, c.r); } else { v = vec4<i32>(c.r, c.r, c.r, c.a); } }
        case 4u: { v = vec4<i32>((c.r & 248) | (c.r >> 5u), (c.g & 252) | (c.g >> 6u), (c.b & 248) | (c.b >> 5u), 255); }
        case 5u: {
            if c.a >= 224 { v = vec4<i32>((c.rgb & vec3<i32>(248)) | (c.rgb >> vec3<u32>(5u)), 255); }
            else { let a = c.a >> 5u; v = vec4<i32>((c.rgb >> vec3<u32>(4u)) * 17, (a << 5u) | (a << 2u) | (a >> 1u)); }
        }
        case 6u: { v = c; }
        case 7u: { v = vec4<i32>(c.a); }
        case 9u: { v = vec4<i32>(c.g); }
        case 10u: { v = vec4<i32>(c.b); }
        case 11u: { v = vec4<i32>(c.r, c.r, c.r, c.g); }
        case 12u: { v = vec4<i32>(c.g, c.g, c.g, c.b); }
        default: { v = vec4<i32>(c.r, c.r, c.r, 0); }
    }
    return vec4<f32>(v) / 255.0;
}

// Copie vers l'image affichée : a = origine, bornes (colonne, ligne) ; c = lignes source / destination (256 = 1),
// première et dernière lignes du filtre, écart des lignes ; d = filtre (trois poids), gamma.
fn gamma(c: vec3<i32>) -> vec3<i32> {
    if SHOW != 0u || p.d.w == 0u { return c; }
    let e = select(1.0 / 2.2, 1.0 / 1.7, p.d.w == 1u);
    return vec3<i32>(pow(vec3<f32>(c) / 255.0, vec3<f32>(e)) * 255.0 + 0.5);
}
fn line(x: u32, y: i32) -> vec3<i32> {
    return raw(p.a.x + x, u32(clamp(y, i32(p.c.y), i32(p.c.z)))).rgb;
}
fn filtered(x: u32, l: u32) -> vec3<i32> {
    let y = i32(select((l * p.c.x) >> 8u, l, p.c.x == 256u) + p.a.y);
    let s = i32(p.c.w);
    if SHOW == 1u || (SHOW == 0u && p.d.x == 0u && p.d.z == 0u && p.d.y == 64u) { return gamma(line(x, y)); }
    let v = (line(x, y - s) * i32(p.d.x) + line(x, y) * i32(p.d.y) + line(x, y + s) * i32(p.d.z)) >> vec3<u32>(6u);
    return gamma(min(v, vec3<i32>(255)));
}
@fragment fn fs_xfb(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let o = vec2<u32>(pos.xy);
    let a = yuv(filtered(o.x, o.y));
    let b = yuv(filtered(o.x ^ 1u, o.y));
    let u = ((a.y + b.y) / 2) - 128;
    let v = ((a.z + b.z) / 2) - 128;
    let c = (a.x - 16) * 76310;
    let r = vec3<i32>(c + 104635 * v + 32768, c - 25690 * u - 53294 * v + 32768, c + 132278 * u + 32768) >> vec3<u32>(16u);
    return vec4<f32>(vec4<i32>(clamp(r, vec3<i32>(0), vec3<i32>(255)), 255)) / 255.0;
}
