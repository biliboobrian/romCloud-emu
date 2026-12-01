// Affichage (image rangée dans le tampon de gpu_view) et relectures (pixels natifs dans un tampon).
struct P { a: vec4<u32>, b: vec4<u32>, c: vec4<u32>, d: vec4<u32> }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var ta: texture_2d<f32>;
@group(0) @binding(2) var tb: texture_2d<f32>;
@group(0) @binding(3) var dep: texture_depth_2d;
@group(0) @binding(4) var<storage, read_write> out: array<u32>;

fn at(t: texture_2d<f32>, q: vec2<u32>) -> u32 {
    let d = textureDimensions(t);
    if q.x >= d.x || q.y >= d.y { return 0xFF000000u; }
    return pack4x8unorm(textureLoad(t, q, 0)) | 0xFF000000u;
}
// a = largeur, hauteur de l'image, k, bit 0 lignes doublées, bit 1 champs séparés ; b = x0, y0, largeur, hauteur
// (natifs) ; c = décalage (colonne, ligne) et pas de lignes dans ta, k de ta ; d = de même pour tb.
@compute @workgroup_size(8, 8)
fn present(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= p.a.x || g.y >= p.a.y { return; }
    let k = p.a.z;
    let at_out = g.y * p.a.x + g.x;
    let x0 = p.b.x * k;
    let y0 = p.b.y * k;
    if g.x < x0 || g.y < y0 || g.x >= x0 + p.b.z * k || g.y >= y0 + p.b.w * k {
        out[at_out] = 0xFF000000u;
        return;
    }
    let x = g.x - x0;
    let y = g.y - y0;
    let dbl = select(1u, 2u, (p.a.w & 1u) != 0u);
    if (p.a.w & 2u) == 0u {
        let q = vec2<u32>(x * p.c.w / k + p.c.x * p.c.w, y * p.c.w / (k * dbl) + p.c.y * p.c.w);
        out[at_out] = at(ta, q);
        return;
    }
    // Lignes paires de ta, impaires de tb.
    let l = y / (k * dbl);
    let sub = (y / dbl) % k;
    if (l & 1u) == 0u {
        out[at_out] = at(ta, vec2<u32>(x * p.c.w / k + p.c.x * p.c.w, (p.c.y + (l >> 1u) * p.c.z) * p.c.w + sub * p.c.w / k));
    } else {
        out[at_out] = at(tb, vec2<u32>(x * p.d.w / k + p.d.x * p.d.w, (p.d.y + (l >> 1u) * p.d.z) * p.d.w + sub * p.d.w / k));
    }
}

// a = origine native, taille native ; b = k, profondeur ?, valeurs hors de la partie allouée (couleur, profondeur).
@compute @workgroup_size(8, 8)
fn read(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= p.a.z || g.y >= p.a.w { return; }
    let q = (p.a.xy + g.xy) * p.b.x + p.b.x / 2u;
    let i = g.y * p.a.z + g.x;
    let d = textureDimensions(ta);
    if q.x >= d.x || q.y >= d.y {
        out[i] = select(p.b.z, p.b.w, p.b.y != 0u);
    } else if p.b.y != 0u {
        out[i] = min(u32(textureLoad(dep, q, 0) * 16777216.0), 0xFFFFFFu);
    } else {
        out[i] = pack4x8unorm(textureLoad(ta, q, 0));
    }
}
