// --- Dessin par le rasteriseur du processeur graphique (ajouté après rdp_gpu.wgsl, HW = vrai) ---
//
// Pour un segment (même image et même profondeur) : l'image est dépliée de l'arène dans une texture de
// couleur (et la profondeur dans une texture de profondeur de 16 bits), les primitives y sont dessinées par
// le rasteriseur (triangle : deux trapèzes bornés par les bords de la console ; rectangle : un quadrilatère),
// profondeur et mélange avec l'image faits par les unités fixes, puis le tout est replié dans l'arène.
// Le nuanceur de fragments reprend l'ombrage du chemin de calcul (`prim`), sans ses tests de couverture.
//
// Paramètres : 0 couleur, 1 pas, 2 32 bits, 3 profondeur, 4 k, 5 largeur, 6 lignes, 7 et 8 taille de la
// cible (la zone du segment : seuls ses pixels passent par la mémoire de tuiles), 9 et 10 origine de la
// zone, 11 largeur de la zone, 12 fils par ligne de groupes, 13 hauteur.

override HWD: bool = true;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @builtin(clip_distances) clip: array<f32, 4>,
    @location(0) @interpolate(flat) pidx: u32,
    // Ombrage (r, g, b, a) et s, t, w : plans de la primitive interpolés par le matériel, sans
    // perspective (ce sont des plans de l'écran ; la division par w reste dans le nuanceur).
    @location(1) @interpolate(linear) shade: vec4<f32>,
    @location(2) @interpolate(linear) stw: vec4<f32>,
}

// Attribut i de la primitive au point (dx, dy) relatif au bord majeur (comme `attr` du chemin de calcul).
fn plane(p: u32, i: u32, dx: f32, dy: f32) -> f32 {
    let o = 14u + i * 3u;
    return pf(p, o) + pf(p, o + 2u) * dy + pf(p, o + 1u) * dx;
}

@vertex
fn vs_prim(@builtin(vertex_index) vi: u32, @builtin(instance_index) p: u32) -> VOut {
    var o: VOut;
    o.pidx = p;
    let k = f32(par(4u));
    let corners = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
    let corner = corners[vi % 6u];
    let part = vi / 6u;
    let rgt = (corner & 1u) != 0u;
    let bottom = (corner & 2u) != 0u;
    let kind = pu(p, 0u);
    let flags = (pu(p, 1u) & ~7u) | PFLAGS;
    var x = 0.0;
    var y = 0.0;
    if kind == 0u {
        let yh = pf(p, 4u);
        let yl = pf(p, 6u);
        let ym = clamp(pf(p, 5u), yh, max(yh, yl));
        let y_top = pf(p, 7u);
        let ya = select(yh, ym, part == 1u);
        let yb = select(ym, max(yl, yh), part == 1u);
        let yy = select(ya, yb, bottom);
        let major = pf(p, 8u) + pf(p, 9u) * (yy - y_top);
        var minor = pf(p, 10u) + pf(p, 11u) * (yy - y_top);
        if part == 1u {
            minor = pf(p, 12u) + pf(p, 13u) * (yy - ym);
        }
        let lft = (flags & 8u) != 0u;
        let left = select(minor, major, lft);
        let right = select(major, minor, lft);
        x = select(left, right, rgt) * k;
        y = yy * k;
    } else if part == 0u {
        x = f32(select(pi(p, 38u), pi(p, 40u), rgt));
        y = f32(select(pi(p, 39u), pi(p, 41u), bottom));
    }
    // Attributs du triangle au coin haut gauche du pixel fin (comme le chemin de calcul) : le matériel
    // les interpole au centre, d'où le demi-pixel retranché.
    if kind == 0u {
        let fx = (x - 0.5) / k;
        let fy = (y - 0.5) / k;
        let dy = fy - pf(p, 7u);
        let dx = fx - (pf(p, 8u) + pf(p, 9u) * dy);
        o.shade = vec4<f32>(plane(p, 0u, dx, dy), plane(p, 1u, dx, dy), plane(p, 2u, dx, dy), plane(p, 3u, dx, dy));
        o.stw = vec4<f32>(plane(p, 4u, dx, dy), plane(p, 5u, dx, dy), plane(p, 6u, dx, dy), 0.0);
    }
    // Profondeur (16 bits, comme dans l'arène) : celle de la primitive, ou le plan du triangle pris au coin
    // haut gauche du pixel fin (comme le chemin de calcul), arrondi vers le bas.
    let s = pu(p, 2u);
    let m = mlo(s);
    var d = 0.0;
    if kind != 0u || (m & (1u << 2u)) != 0u {
        d = f32(min(su(s, 18u) << 1u, 0xFFFFu)) / 65535.0;
    } else if (PFLAGS & 4u) != 0u {
        let fx = (x - 0.5) / k;
        let fy = (y - 0.5) / k;
        let dy = fy - pf(p, 7u);
        let dx = fx - (pf(p, 8u) + pf(p, 9u) * dy);
        d = (plane(p, 7u, dx, dy) * 2.0 - 0.5) / 65535.0;
    }
    // Décalque : profondeur égale à 64 près (approché : plus proche de 64 accepté).
    if ((m >> 10u) & 3u) == 3u {
        d -= 64.0 / 65535.0;
    }
    // Cible : la zone du segment (origine aux paramètres 9 et 10, taille 7 × 8).
    o.pos = vec4<f32>((x - f32(par(9u))) / f32(par(7u)) * 2.0 - 1.0, 1.0 - (y - f32(par(10u))) / f32(par(8u)) * 2.0, d, 1.0);
    // Découpe ∩ rectangle englobant (mots 48 à 51, pixels fins) : centres des pixels gardés.
    o.clip[0] = x - (f32(pi(p, 48u)) + 0.25);
    o.clip[1] = (f32(pi(p, 50u)) - 0.25) - x;
    o.clip[2] = y - (f32(pi(p, 49u)) + 0.25);
    o.clip[3] = (f32(pi(p, 51u)) - 0.25) - y;
    return o;
}

struct FOut {
    @location(0) @blend_src(0) c: vec4<f32>,
    @location(0) @blend_src(1) w: vec4<f32>,
}

@fragment
fn fs_prim(@builtin(position) pos: vec4<f32>, @location(0) @interpolate(flat) p: u32, @location(1) @interpolate(linear) shade: vec4<f32>, @location(2) @interpolate(linear) stw: vec4<f32>) -> FOut {
    hw_attr = array<f32, 7>(shade.x, shade.y, shade.z, shade.w, stw.x, stw.y, stw.z);
    hw_ok = false;
    hw_w = 1.0;
    prim(p, i32(pos.x) + i32(par(9u)), i32(pos.y) + i32(par(10u)), i32(par(4u)));
    // Rejet seulement pour les réglages qui le demandent (comparaison d'alpha, couverture) : sans `discard`
    // dans le programme, le test de profondeur se fait avant l'ombrage.
    if HWD && !hw_ok {
        discard;
    }
    var c = clamp(hw_c, vec4<i32>(0), vec4<i32>(255));
    // Image de 16 bits : couleur ramenée à 5 bits (telle qu'elle sera gardée) quand elle remplace l'image.
    // (Bit d'alpha toujours posé, comme to5551 le fait au dessin.)
    if !bpp32() {
        if hw_w >= 1.0 {
            c = from5551(to5551(c));
        }
        c.w = 255;
    }
    var o: FOut;
    o.c = vec4<f32>(c) / 255.0;
    o.w = vec4<f32>(hw_w);
    return o;
}

// Dépliage : la zone de l'image (et de la profondeur) tirée de l'arène.
@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let xy = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(xy[vi], 0.0, 1.0);
}

fn unpack_color(x: u32, y: u32) -> vec4<f32> {
    let v = arena[par(0u) + y * par(1u) + x];
    var c: vec4<i32>;
    if bpp32() {
        c = vec4<i32>(i32(v >> 24u), i32((v >> 16u) & 0xFFu), i32((v >> 8u) & 0xFFu), i32(v & 0xFFu));
    } else {
        c = from5551(v & 0xFFFFu);
    }
    return vec4<f32>(c) / 255.0;
}

struct UOut {
    @location(0) c: vec4<f32>,
    @builtin(frag_depth) d: f32,
}

@fragment
fn fs_unpack_z(@builtin(position) pos: vec4<f32>) -> UOut {
    let x = u32(pos.x) + par(9u);
    let y = u32(pos.y) + par(10u);
    var o: UOut;
    o.c = unpack_color(x, y);
    o.d = f32(arena[par(3u) + y * par(1u) + x] & 0xFFFFu) / 65535.0;
    return o;
}

// Profondeur seule (la couleur n'est pas écrite : masque vide).
@fragment
fn fs_unpack_d(@builtin(position) pos: vec4<f32>) -> UOut {
    let x = u32(pos.x) + par(9u);
    let y = u32(pos.y) + par(10u);
    var o: UOut;
    o.c = vec4<f32>(0.0);
    o.d = f32(arena[par(3u) + y * par(1u) + x] & 0xFFFFu) / 65535.0;
    return o;
}

@fragment
fn fs_unpack(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return unpack_color(u32(pos.x) + par(9u), u32(pos.y) + par(10u));
}

// Repli : la zone dessinée remise dans l'arène (format de la console).
@group(1) @binding(0) var ctex: texture_2d<f32>;
@group(1) @binding(1) var dtex: texture_depth_2d;

@compute @workgroup_size(8, 8)
fn pack(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= par(11u) || g.y >= par(13u) {
        return;
    }
    // Zone (origine 9 et 10) de la texture de l'image, aux mêmes coordonnées dans l'arène ; couleur si le
    // paramètre 0 la désigne, profondeur si le paramètre 3.
    let x = par(9u) + g.x;
    let y = par(10u) + g.y;
    if par(0u) != NONE {
        let c = vec4<i32>(round(textureLoad(ctex, vec2<u32>(x, y), 0) * 255.0));
        let ci = par(0u) + y * par(1u) + x;
        if bpp32() {
            let q = vec4<u32>(clamp(c, vec4<i32>(0), vec4<i32>(255)));
            let v = (q.x << 24u) | (q.y << 16u) | (q.z << 8u) | q.w;
            if v != arena[ci] {
                arena[ci] = v;
                mark(ci);
            }
        } else {
            // Bit d'alpha gardé tel quel (pixels non dessinés : valeur d'origine exacte).
            let q = vec4<u32>(clamp(c, vec4<i32>(0), vec4<i32>(255))) >> vec4<u32>(3u);
            arena[ci] = (q.x << 11u) | (q.y << 6u) | (q.z << 1u) | select(0u, 1u, c.w >= 128);
        }
    }
    if par(3u) != NONE {
        let d = textureLoad(dtex, vec2<u32>(x, y), 0);
        arena[par(3u) + y * par(1u) + x] = u32(round(d * 65535.0));
    }
}

// Couleur d'un texel de la texture de couleur, au format de l'image (16 bits : ramenée à 5 bits comme au
// repli, pour que l'affichage et la RDRAM voient les mêmes couleurs que par l'arène).
fn tex_word(x: u32, y: u32) -> u32 {
    let c = vec4<u32>(clamp(vec4<i32>(round(textureLoad(ctex, vec2<u32>(x, y), 0) * 255.0)), vec4<i32>(0), vec4<i32>(255)));
    if bpp32() {
        return (c.x << 24u) | (c.y << 16u) | (c.z << 8u) | c.w;
    }
    let q = c >> vec4<u32>(3u);
    return (q.x << 11u) | (q.y << 6u) | (q.z << 1u) | select(0u, 1u, c.w >= 128u);
}

// Affichage tiré de la texture de couleur (plus récente que l'arène) : mêmes paramètres que `present`.
@compute @workgroup_size(64)
fn present_tex(@builtin(global_invocation_id) g: vec3<u32>) {
    let ow = par(8u);
    let i = g.x + g.y * par(12u);
    if i >= ow * par(9u) {
        return;
    }
    let x = i % ow;
    let y = i / ow;
    let k = par(4u);
    let c = tex_word(par(11u) * k + x, par(10u) * k + y);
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

// Recopie tirée de la texture de couleur (paramètre 14 = 0) ou de profondeur (1) : mêmes sorties que
// `resolve` (32 bits : le drapeau vaut toujours 1, la copie native départage).
@compute @workgroup_size(64)
fn resolve_tex(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = par(5u);
    let i = g.x + g.y * par(12u);
    let k = par(4u);
    let depth = par(14u) == 1u;
    if !bpp32() {
        let total = w * par(6u);
        let p0 = 2u * i;
        if p0 >= total {
            return;
        }
        var pair = 0u;
        for (var h = 0u; h < 2u; h++) {
            let p = p0 + h;
            if p < total {
                let x = (p % w) * k;
                let y = (par(10u) + p / w) * k;
                var v = 0u;
                if depth {
                    v = u32(round(textureLoad(dtex, vec2<u32>(x, y), 0) * 65535.0));
                } else {
                    v = tex_word(x, y);
                }
                pair |= (v & 0xFFFFu) << (16u * h);
            }
        }
        io[i] = pair;
        return;
    }
    if i >= w * par(6u) {
        return;
    }
    io[2u * i] = tex_word((i % w) * k, (par(10u) + i / w) * k);
    io[2u * i + 1u] = 1u;
}

// Remplissage d'une image qui sert de profondeur (effacement par un rectangle de remplissage) : écrit dans
// la texture de profondeur (valeur brute de 16 bits, comme dans l'arène), sans passer par la couleur.
@fragment
fn fs_fill_z(@builtin(position) pos: vec4<f32>, @location(0) @interpolate(flat) p: u32) -> @builtin(frag_depth) f32 {
    let fc = su(pu(p, 2u), 36u);
    let x = i32(pos.x) + i32(par(9u));
    let v = select(fc & 0xFFFFu, fc >> 16u, ((x / i32(par(4u))) & 1) == 0);
    return f32(v) / 65535.0;
}

// Profondeur seule dépliée, sans couleur jointe.
@fragment
fn fs_unpack_dz(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    let x = u32(pos.x) + par(9u);
    let y = u32(pos.y) + par(10u);
    return f32(arena[par(3u) + y * par(1u) + x] & 0xFFFFu) / 65535.0;
}

// Pixels changés par le processeur (mêmes données que `upload` : valeur et drapeau par pixel natif, lignes
// à partir du paramètre 10) reportés aussi dans les textures à jour de l'image (sans repli ni dépliage).
fn upload_px(pos: vec4<f32>) -> vec2<u32> {
    let k = par(4u);
    let nx = u32(pos.x) / k;
    let ny = u32(pos.y) / k;
    if ny < par(10u) || ny - par(10u) >= par(6u) || nx >= par(5u) {
        return vec2<u32>(0u);
    }
    let i = (ny - par(10u)) * par(5u) + nx;
    return vec2<u32>(io[2u * i], io[2u * i + 1u]);
}

@fragment
fn fs_upload(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let u = upload_px(pos);
    if u.y == 0u {
        discard;
    }
    var c: vec4<i32>;
    if bpp32() {
        c = vec4<i32>(i32(u.x >> 24u), i32((u.x >> 16u) & 0xFFu), i32((u.x >> 8u) & 0xFFu), i32(u.x & 0xFFu));
    } else {
        c = from5551(u.x & 0xFFFFu);
    }
    return vec4<f32>(c) / 255.0;
}

@fragment
fn fs_upload_z(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    let u = upload_px(pos);
    if u.y == 0u {
        discard;
    }
    return f32(u.x & 0xFFFFu) / 65535.0;
}
