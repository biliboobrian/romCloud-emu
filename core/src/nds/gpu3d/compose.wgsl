// Composition finale des deux écrans à l'échelle k : le moteur 2D (processeur) décrit chaque pixel par deux
// mots (voir `gpu2d::Gpu::layers`), la couche 3D vient du rendu fin. Mêmes formules entières que le moteur 2D :
// à l'échelle 1, l'image est celle du processeur au bit près.

struct U {
    w: u32,
    h: u32,
    k: u32,
    zero: u32,
    fault: u32,
    screen: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> u: U;
// Couche 3D : 256k × 192k, 6 bits par composante, opacité en 24-28.
@group(0) @binding(1) var<storage, read> gx: array<u32>;
// Deux mots par pixel (haut puis bas), puis un mot par ligne.
@group(0) @binding(2) var<storage, read> layers: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;

const W: u32 = 256u;
const H: u32 = 192u;

fn un3(c: u32) -> vec3<u32> {
    return vec3<u32>(c & 63u, (c >> 8u) & 63u, (c >> 16u) & 63u);
}

@compute @workgroup_size(8, 8)
fn compose(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.w || gid.y >= u.h {
        return;
    }
    let k = u.k;
    let sy = gid.y / k;
    let i = (sy * W + gid.x / k) * 2u;
    let c0 = layers[i];
    let w1 = layers[i + 1u];
    let kind = w1 >> 28u;
    let o = gid.y * u.w + gid.x;
    if kind == 0u {
        out[o] = c0;
        return;
    }
    let line = layers[W * H * 4u + sy];
    // Pixel de la 3D : décalé par BG0HOFS, sur 512 pixels.
    let s = (gid.x + (line & 0x1FFu) * k) & (512u * k - 1u);
    var g = 0u;
    if s < W * k {
        let yy = gid.y - select(0u, H * k, sy >= H);
        g = gx[yy * W * k + s];
    }
    let al = (g >> 24u) & 31u;
    if al == 0u || u.fault == 9u {
        out[o] = c0;
        return;
    }
    let p = vec3<u32>(w1 & 63u, (w1 >> 6u) & 63u, (w1 >> 12u) & 63u);
    let ea = (w1 >> 18u) & 31u;
    let eb = (w1 >> 23u) & 31u;
    let t = un3(g);
    var c: vec3<u32>;
    switch kind {
        // 3D au-dessus : seule, mêlée selon son opacité à la couche du dessous, éclaircie, assombrie.
        case 1u { c = t; }
        case 2u { c = min((t * (al + 1u) + p * (31u - al) + 16u) >> vec3<u32>(5u), vec3<u32>(63u)); }
        case 3u { c = t + (((63u - t) * ea + 8u) >> vec3<u32>(4u)); }
        case 4u { c = t - ((t * ea + 7u) >> vec3<u32>(4u)); }
        // 3D en seconde cible sous la couche p.
        case 5u { c = min((p * ea + t * eb + 8u) >> vec3<u32>(4u), vec3<u32>(63u)); }
        // 3D présente mais sans effet sur la couleur.
        default { c = p; }
    }
    if u.fault == 10u {
        c = t;
    }
    // Luminosité générale de l'écran.
    let f = (line >> 18u) & 31u;
    switch (line >> 16u) & 3u {
        case 1u { c = c + (((63u - c) * f + 8u) >> vec3<u32>(4u)); }
        case 2u { c = c - ((c * f + 7u) >> vec3<u32>(4u)); }
        default {}
    }
    let c8 = (c << vec3<u32>(2u)) | (c >> vec3<u32>(4u));
    out[o] = 0xFF000000u | c8.x | (c8.y << 8u) | (c8.z << 16u);
}
