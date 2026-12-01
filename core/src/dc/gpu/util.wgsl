// Reprise d'un passage, affichage, image prise comme texture, image ramenée à la taille de la console.

struct U {
    w: array<vec4<u32>, 4>,
}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> a: array<u32>;
@group(0) @binding(2) var<storage, read> b: array<u32>;
@group(0) @binding(3) var<storage, read_write> o: array<u32>;
@group(1) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;

fn split(v: u32) -> vec4<u32> {
    return vec4<u32>((v >> 16u) & 255u, (v >> 8u) & 255u, v & 255u, v >> 24u);
}

// --- Passage suivant : couleur et profondeur reprises des tampons ---

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((i << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(i & 2u) * 2.0, 0.0, 1.0);
}
struct Back {
    @location(0) c: vec4<f32>,
    @builtin(frag_depth) z: f32,
}
@fragment
fn fs_back(@builtin(position) p: vec4<f32>) -> Back {
    let i = u32(p.y) * u.w[0].x + u32(p.x);
    return Back(vec4<f32>(split(a[i])) / 255.0, bitcast<f32>(b[i * 2u]));
}

// --- Conversion de la sortie (comme `pack16`) ---

const BAYER = array<u32, 16>(0u, 8u, 2u, 10u, 12u, 4u, 14u, 6u, 3u, 11u, 1u, 9u, 15u, 7u, 13u, 5u);

fn quant(v: u32, d: u32, s: u32) -> u32 {
    return min(v + ((d << s) >> 4u), 255u) >> s;
}
fn pack16(ctrl: u32, c: vec4<u32>, x: u32, y: u32) -> u32 {
    var d = 0u;
    if (ctrl & 8u) != 0u {
        var t = BAYER;
        d = t[(y & 3u) * 4u + (x & 3u)];
    }
    switch ctrl & 7u {
        case 0u: { return ((ctrl & 0x8000u)) | (quant(c.r, d, 3u) << 10u) | (quant(c.g, d, 3u) << 5u) | quant(c.b, d, 3u); }
        case 1u: { return (quant(c.r, d, 3u) << 11u) | (quant(c.g, d, 2u) << 5u) | quant(c.b, d, 3u); }
        case 2u: { return ((c.a >> 4u) << 12u) | (quant(c.r, d, 4u) << 8u) | (quant(c.g, d, 4u) << 4u) | quant(c.b, d, 4u); }
        default: { return (u32(c.a >= ((ctrl >> 16u) & 255u)) << 15u) | (quant(c.r, d, 3u) << 10u) | (quant(c.g, d, 3u) << 5u) | quant(c.b, d, 3u); }
    }
}

// --- Image affichée ---
// w0 : largeur et hauteur de sortie, finesse de la sortie, entrelacé ;
// w1 : lignes de la console, largeur lue, profondeur (FB_R_CTRL), complément ;
// w2, w3 (une par champ) : première ligne, pas en lignes, FB_W_CTRL | réductions << 24, largeur | finesse << 16 ;
// la colonne de départ est dans les 16 bits forts de la première ligne.

fn pixel(second: bool, i: u32) -> vec4<u32> {
    if second {
        return split(b[min(i, arrayLength(&b) - 1u)]);
    }
    return split(a[min(i, arrayLength(&a) - 1u)]);
}
fn avg(p: vec4<u32>, q: vec4<u32>) -> vec4<u32> {
    return (p >> vec4<u32>(1u)) + (q >> vec4<u32>(1u)) + (p & q & vec4<u32>(1u));
}
// Pixel (x, y) de l'image de la console, à la place (sx, sy) dans ce pixel (en 1/kk).
fn native(second: bool, d: vec4<u32>, x: u32, y: u32, s: vec2<u32>) -> vec4<u32> {
    let kk = d.w >> 16u;
    let w = d.w & 0xFFFFu;
    return pixel(second, (y * kk + s.y) * (w * kk) + x * kk + s.x);
}
// Facteur vertical en 1/1024 dans `vs` (0 : aucun) ; horizontale : `half`.
fn line(second: bool, d: vec4<u32>, x: u32, y: u32, s: vec2<u32>, half: bool) -> vec4<u32> {
    if half {
        return avg(native(second, d, 2u * x, y, s), native(second, d, 2u * x + 1u, y, s));
    }
    return native(second, d, x, y, s);
}

@compute @workgroup_size(8, 8)
fn present(@builtin(global_invocation_id) g: vec3<u32>) {
    let w0 = u.w[0];
    let w1 = u.w[1];
    if g.x >= w0.x || g.y >= w0.y {
        return;
    }
    let k = w0.z;
    let n = g.xy / k;
    let sub = g.xy % k;
    let sy = n.y * w1.x / 480u;
    let inter = (w0.w & 1u) != 0u;
    let second = inter && (sy & 1u) != 0u;
    let d = select(u.w[2], u.w[3], second);
    let ly = select(sy, sy >> 1u, inter);
    let y = (d.x & 0xFFFFu) + ly * d.y;
    let x = (d.x >> 16u) + n.x * w1.y / 640u;
    let kk = d.w >> 16u;
    let s = sub * kk / k;
    let half = (d.z & 0x1000000u) != 0u;
    let vs = w0.w >> 8u;
    var c: vec4<u32>;
    if vs != 0u {
        let y0 = y * vs / 1024u;
        if vs < 1024u {
            // Image agrandie en hauteur : la ligne exacte, à la finesse du dessin.
            let fy = (y * kk + s.y) * vs / 1024u;
            c = line(second, d, x, fy / kk, vec2<u32>(s.x, fy % kk), half);
        } else {
            c = avg(line(second, d, x, y0, s, half), line(second, d, x, y0 + 1u, s, half));
        }
    } else {
        c = line(second, d, x, y, s, half);
    }
    if kk == 1u && w1.z < 2u {
        let v = pack16(d.z, c, x, y);
        let t = w1.w;
        if w1.z == 0u {
            c = vec4<u32>((((v >> 10u) & 31u) << 3u) | t, (((v >> 5u) & 31u) << 3u) | t, ((v & 31u) << 3u) | t, 255u);
        } else {
            c = vec4<u32>(((v >> 11u) << 3u) | t, (((v >> 5u) & 63u) << 2u) | (t >> 1u), ((v & 31u) << 3u) | t, 255u);
        }
    }
    o[g.y * w0.x + g.x] = 0xFF000000u | (c.b << 16u) | (c.g << 8u) | c.r;
}

// --- Image prise comme texture ---
// w0 : largeur et hauteur de la texture, largeur de l'image, finesse ; w1 : largeur et hauteur valables,
// FB_W_CTRL, colonne | ligne << 16 de départ.

fn e5(v: u32) -> u32 {
    return (v << 3u) | (v >> 2u);
}

@compute @workgroup_size(8, 8)
fn totex(@builtin(global_invocation_id) g: vec3<u32>) {
    let w0 = u.w[0];
    let w1 = u.w[1];
    if g.x >= w0.x * w0.w || g.y >= w0.y * w0.w {
        return;
    }
    let x = g.x + (w1.w & 0xFFFFu) * w0.w;
    let y = g.y + (w1.w >> 16u) * w0.w;
    var c = vec4<u32>(0u);
    if x < w1.x * w0.w && y < w1.y * w0.w {
        c = split(a[y * w0.z * w0.w + x]);
        let fmt = w1.z & 7u;
        let v = pack16(w1.z, c, x / w0.w, y / w0.w);
        if w0.w == 1u {
            switch fmt {
                case 1u: { c = vec4<u32>(e5(v >> 11u), (((v >> 5u) & 63u) << 2u) | ((v >> 9u) & 3u), e5(v & 31u), 255u); }
                case 2u: { c = vec4<u32>((v >> 8u) & 15u, (v >> 4u) & 15u, v & 15u, v >> 12u) * 17u; }
                default: { c = vec4<u32>(e5((v >> 10u) & 31u), e5((v >> 5u) & 31u), e5(v & 31u), (v >> 15u) * 255u); }
            }
        } else {
            // Plus fin que la console : couleurs entières, alpha du format.
            switch fmt {
                case 1u: { c.a = 255u; }
                case 2u: { c.a = (c.a >> 4u) * 17u; }
                default: { c.a = (v >> 15u) * 255u; }
            }
        }
    }
    textureStore(dst, g.xy, vec4<f32>(c) / 255.0);
}

// --- Taille de la console : le pixel du milieu de chaque carré ---

@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) g: vec3<u32>) {
    let w0 = u.w[0];
    if g.x >= w0.x || g.y >= w0.y {
        return;
    }
    let k = w0.z;
    o[g.y * w0.x + g.x] = a[(g.y * k + k / 2u) * w0.x * k + g.x * k + k / 2u];
}
