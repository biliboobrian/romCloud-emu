// RDP de la Nintendo 64 sur le processeur graphique : même calcul que le dessin en logiciel (rdp.rs),
// un fil par pixel natif (k × k pixels en résolution interne). Chaque fil parcourt dans l'ordre les
// primitives de sa tuile (8 × 8 pixels natifs) : l'ordre de dessin est gardé sans synchronisation.
//
// Données (mots de 32 bits) : primitives (PW mots), états (SW mots), instantanés de la TMEM (1024 mots,
// octets grand-boutistes), listes des tuiles, et l'arène des images (une valeur au format de la console
// par pixel) avec un bit « dessiné » par pixel.

const PW: u32 = 52u;
const SW: u32 = 212u;
const TILE_PACKED: u32 = 180u;
const TILE_BASE: u32 = 44u;
const NONE: u32 = 0xFFFFFFFFu;
// Programme spécialisé : réglages fixés à sa création (le pilote retire tout le code qui ne les concerne
// pas ; un programme qui sait tout faire occupait trop de registres sur les processeurs graphiques
// mobiles). Sélecteurs du combineur (deux cycles), modes (bits 0-31 et 32-55), genres de texels des
// tuiles t et t + 1, genre de primitive (0 triangle, 1 rectangle texturé, 2 remplissage) et ses drapeaux
// (1 couleur, 2 texture, 4 profondeur).
override CC0: u32 = 0u;
override CC1: u32 = 0u;
override CC2: u32 = 0u;
override CC3: u32 = 0u;
override CC4: u32 = 0u;
override CC5: u32 = 0u;
override CC6: u32 = 0u;
override CC7: u32 = 0u;
override CC8: u32 = 0u;
override CC9: u32 = 0u;
override CC10: u32 = 0u;
override CC11: u32 = 0u;
override CC12: u32 = 0u;
override CC13: u32 = 0u;
override CC14: u32 = 0u;
override CC15: u32 = 0u;
override MLO: u32 = 0u;
override MHI: u32 = 0u;
override KIND0: u32 = 0u;
override KIND1: u32 = 0u;
override PKIND: u32 = 0u;
override PFLAGS: u32 = 0u;
// Dessin par le rasteriseur du processeur graphique (programme de rdp_gpu_hw.wgsl) : la couverture vient
// du matériel, profondeur et mélange avec l'image des unités fixes ; le nuanceur ne lit pas l'arène.
override HW: bool = false;

fn cc(i: u32) -> u32 {
    switch i {
        case 0u: { return CC0; }
        case 1u: { return CC1; }
        case 2u: { return CC2; }
        case 3u: { return CC3; }
        case 4u: { return CC4; }
        case 5u: { return CC5; }
        case 6u: { return CC6; }
        case 7u: { return CC7; }
        case 8u: { return CC8; }
        case 9u: { return CC9; }
        case 10u: { return CC10; }
        case 11u: { return CC11; }
        case 12u: { return CC12; }
        case 13u: { return CC13; }
        case 14u: { return CC14; }
        default: { return CC15; }
    }
}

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
// Textures des rectangles agrandies par xBRZ (lissage des images 2D).
@group(0) @binding(8) var<storage, read> hires: array<u32>;

// Paramètres : 0 couleur (début), 1 pixels par ligne (fins), 2 couleur sur 32 bits, 3 profondeur (début
// ou NONE), 4 facteur k, 5 largeur native, 6 lignes natives, 7 tuiles par ligne, 8 lignes de tuiles
// (dessin) ou 8-9 taille de sortie (affichage), 10-11 ligne et colonne de départ (affichage).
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
fn mlo(s: u32) -> u32 { return MLO; }
fn mhi(s: u32) -> u32 { return MHI; }
fn cycle_type(s: u32) -> u32 { return (mhi(s) >> 20u) & 3u; }

// --- TMEM ---

var<private> snap: u32;

fn tb(a: u32) -> u32 {
    let a2 = a & 0xFFFu;
    let w = tmems[snap * 1024u + (a2 >> 2u)];
    return (w >> ((3u - (a2 & 3u)) * 8u)) & 0xFFu;
}

// Demi-mot de la TMEM à une adresse paire (ses deux octets sont dans le même mot : une seule lecture).
fn th(a: u32) -> u32 {
    let a2 = a & 0xFFEu;
    let w = tmems[snap * 1024u + (a2 >> 2u)];
    return (w >> ((2u - (a2 & 2u)) * 8u)) & 0xFFFFu;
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
    let c = th(a);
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

fn texel(s: u32, kind: u32, base: u32, line: u32, pal: u32, x: u32, t: u32) -> vec4<i32> {
    // Lignes impaires rangées avec leurs mots de 32 bits échangés.
    let sw = (t & 1u) << 2u;
    let row = base + t * line;
    switch kind {
        case 0u: {
            return from5551(th(row + ((x * 2u) ^ sw)));
        }
        case 1u: {
            let a = (row + ((x * 2u) ^ sw)) & 0x7FFu;
            let rg = th(a);
            let ba = th(a | 0x800u);
            return vec4<i32>(i32(rg >> 8u), i32(rg & 0xFFu), i32(ba >> 8u), i32(ba & 0xFFu));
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
            let c = th(row + ((x * 2u) ^ sw));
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

// Relief : pente de la hauteur (luminance) au point du dernier filtrage bilinéaire.
// Pente (s, t) continue, mêlée aux coins de la case (différences avec la colonne et la ligne suivantes).
var<private> rg: vec2<f32>;
var<private> rh_ok: bool;

fn tex_sample(s: u32, tile: u32, kind: u32, s_in: i32, t_in: i32) -> vec4<i32> {
    // Tuile regroupée (4 mots, voir gpu_state_words).
    let pt = s * SW + TILE_PACKED + tile * 4u;
    let w0 = states[pt];
    let w1 = states[pt + 1u];
    let w2 = bitcast<i32>(states[pt + 2u]);
    let w3 = states[pt + 3u];
    let ss = tshift(s_in, w0 & 15u) - (i32(w1 & 0xFFFFu) << 3u);
    let tt = tshift(t_in, (w0 >> 4u) & 15u) - (i32(w1 >> 16u) << 3u);
    let si_ = ss >> 5u;
    let ti_ = tt >> 5u;
    let max_s = (w2 << 16u) >> 16u;
    let max_t = w2 >> 16u;
    let mask_s = (w0 >> 8u) & 15u;
    let ms = ((w0 >> 17u) & 1u) != 0u;
    let cs = ((w0 >> 16u) & 1u) != 0u;
    let mask_t = (w0 >> 12u) & 15u;
    let mt = ((w0 >> 19u) & 1u) != 0u;
    let ct = ((w0 >> 18u) & 1u) != 0u;
    let base = w3 & 0xFFFu;
    let line = (w3 >> 12u) & 0xFFFu;
    let pal = (w3 >> 24u) & 15u;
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
        // En flottants (exacts : tout reste sous 2^24), plus rapides que les produits entiers.
        let gs = f32(fs);
        let gt = f32(ft);
        let wa = (32.0 - gs) * (32.0 - gt);
        let wb = gs * (32.0 - gt);
        let wc = (32.0 - gs) * gt;
        let wd = gs * gt;
        let r = vec4<f32>(a) * wa + vec4<f32>(b) * wb + vec4<f32>(c) * wc + vec4<f32>(d) * wd;
        if (PFLAGS & 33u) == 33u {
            // Hauteurs h(i, j) de la case (0-1) et de la colonne / ligne suivantes (2) ; pentes avant aux
            // quatre coins, mêlées comme le filtrage : pente continue d'une case à l'autre.
            let s2 = u32(wrap(si_ + 2, mask_s, ms, cs, max_s));
            let t2 = u32(wrap(ti_ + 2, mask_t, mt, ct, max_t));
            let h00 = tex_lum(a);
            let h10 = tex_lum(b);
            let h01 = tex_lum(c);
            let h11 = tex_lum(d);
            let h20 = tex_lum(texel(s, kind, base, line, pal, s2, t0));
            let h21 = tex_lum(texel(s, kind, base, line, pal, s2, t1));
            let h02 = tex_lum(texel(s, kind, base, line, pal, s0, t2));
            let h12 = tex_lum(texel(s, kind, base, line, pal, s1, t2));
            let fx = gs * (1.0 / 32.0);
            let fy = gt * (1.0 / 32.0);
            let gx = mix(mix(h10 - h00, h20 - h10, fx), mix(h11 - h01, h21 - h11, fx), fy);
            let gy = mix(mix(h01 - h00, h11 - h10, fx), mix(h02 - h01, h12 - h11, fx), fy);
            rg = vec2<f32>(gx, gy);
            rh_ok = true;
        }
        return vec4<i32>(floor(r * (1.0 / 1024.0)));
    }
    return texel(s, kind, base, line, pal, u32(wrap(si_, mask_s, ms, cs, max_s)), u32(wrap(ti_, mask_t, mt, ct, max_t)));
}

// --- xBRZ des images 2D : tuile agrandie par le processeur (xbrz.rs), lue au pixel voulu ---

// Texel agrandi au point (s_in, t_in) (1/32 de texel) : `at` emplacement dans `hires`, `info` largeur |
// hauteur << 12 | facteur << 24 (pixels 0xAABBGGRR).
fn tex_sample_hires(s: u32, tile: u32, s_in: i32, t_in: i32, at: u32, info: u32) -> vec4<i32> {
    let pt = s * SW + TILE_PACKED + tile * 4u;
    let w0 = states[pt];
    let w1 = states[pt + 1u];
    let w2 = bitcast<i32>(states[pt + 2u]);
    let ss = tshift(s_in, w0 & 15u) - (i32(w1 & 0xFFFFu) << 3u);
    let tt = tshift(t_in, (w0 >> 4u) & 15u) - (i32(w1 >> 16u) << 3u);
    let si = u32(wrap(ss >> 5u, (w0 >> 8u) & 15u, ((w0 >> 17u) & 1u) != 0u, ((w0 >> 16u) & 1u) != 0u, (w2 << 16u) >> 16u));
    let ti = u32(wrap(tt >> 5u, (w0 >> 12u) & 15u, ((w0 >> 19u) & 1u) != 0u, ((w0 >> 18u) & 1u) != 0u, w2 >> 16u));
    let w = info & 0xFFFu;
    let h = (info >> 12u) & 0xFFFu;
    let n = info >> 24u;
    let hx = min(si, w - 1u) * n + min(u32(ss & 31) * n / 32u, n - 1u);
    let hy = min(ti, h - 1u) * n + min(u32(tt & 31) * n / 32u, n - 1u);
    // Couleurs prémultipliées par l'alpha : rendues entières.
    let c = unpack4x8unorm(hires[at + hy * w * n + hx]);
    let rgb = select(vec3<f32>(0.0), min(c.xyz / c.w, vec3<f32>(1.0)), c.w > 0.0);
    return vec4<i32>(vec4<f32>(rgb, c.w) * 255.0 + 0.5);
}

// --- Lissage des images 2D (rectangles texturés en résolution interne) ---

// Filtrage bilinéaire imposé (même en mode copie ou point par point) ; pour les texels à alpha d'un bit
// (RGBA16, palettes), couleurs pondérées par l'alpha : les texels transparents (couleur sans valeur)
// ne bavent pas sur les bords.
fn tex_sample_smooth(s: u32, tile: u32, kind: u32, s_in: i32, t_in: i32) -> vec4<i32> {
    let pt = s * SW + TILE_PACKED + tile * 4u;
    let w0 = states[pt];
    let w1 = states[pt + 1u];
    let w2 = bitcast<i32>(states[pt + 2u]);
    let w3 = states[pt + 3u];
    let ss = tshift(s_in, w0 & 15u) - (i32(w1 & 0xFFFFu) << 3u);
    let tt = tshift(t_in, (w0 >> 4u) & 15u) - (i32(w1 >> 16u) << 3u);
    let si_ = ss >> 5u;
    let ti_ = tt >> 5u;
    let max_s = (w2 << 16u) >> 16u;
    let max_t = w2 >> 16u;
    let mask_s = (w0 >> 8u) & 15u;
    let ms = ((w0 >> 17u) & 1u) != 0u;
    let cs = ((w0 >> 16u) & 1u) != 0u;
    let mask_t = (w0 >> 12u) & 15u;
    let mt = ((w0 >> 19u) & 1u) != 0u;
    let ct = ((w0 >> 18u) & 1u) != 0u;
    let base = w3 & 0xFFFu;
    let line = (w3 >> 12u) & 0xFFFu;
    let pal = (w3 >> 24u) & 15u;
    let s0 = u32(wrap(si_, mask_s, ms, cs, max_s));
    let s1 = u32(wrap(si_ + 1, mask_s, ms, cs, max_s));
    let t0 = u32(wrap(ti_, mask_t, mt, ct, max_t));
    let t1 = u32(wrap(ti_ + 1, mask_t, mt, ct, max_t));
    let a = vec4<f32>(texel(s, kind, base, line, pal, s0, t0));
    let b = vec4<f32>(texel(s, kind, base, line, pal, s1, t0));
    let c = vec4<f32>(texel(s, kind, base, line, pal, s0, t1));
    let d = vec4<f32>(texel(s, kind, base, line, pal, s1, t1));
    let fs = f32(ss & 31) / 32.0;
    let ft = f32(tt & 31) / 32.0;
    let w = vec4<f32>((1.0 - fs) * (1.0 - ft), fs * (1.0 - ft), (1.0 - fs) * ft, fs * ft);
    let alpha = w.x * a.w + w.y * b.w + w.z * c.w + w.w * d.w;
    var rgb = w.x * a.xyz + w.y * b.xyz + w.z * c.xyz + w.w * d.xyz;
    if (kind == K_RGBA16 || kind == K_CI4 || kind == K_CI8) && alpha > 0.5 {
        rgb = (w.x * a.w * a.xyz + w.y * b.w * b.xyz + w.z * c.w * c.xyz + w.w * d.w * d.xyz) / alpha;
    }
    return vec4<i32>(vec4<f32>(rgb, alpha) + 0.5);
}

// --- Relief des textures (normales de Sobel, lumière du jeu) ---

fn tex_lum(c: vec4<i32>) -> f32 {
    return (f32(c.x) * 0.30 + f32(c.y) * 0.59 + f32(c.z) * 0.11) * (1.0 / 255.0);
}

// Pente de la hauteur (luminance) de la texture au texel du point (s, t) : différences centrées, en
// hauteur par texel selon s et t.
fn tex_grad(s: u32, tile: u32, kind: u32, s_in: i32, t_in: i32) -> vec2<f32> {
    let pt = s * SW + TILE_PACKED + tile * 4u;
    let w0 = states[pt];
    let w1 = states[pt + 1u];
    let w2 = bitcast<i32>(states[pt + 2u]);
    let w3 = states[pt + 3u];
    let ss = tshift(s_in, w0 & 15u) - (i32(w1 & 0xFFFFu) << 3u);
    let tt = tshift(t_in, (w0 >> 4u) & 15u) - (i32(w1 >> 16u) << 3u);
    let si_ = ss >> 5u;
    let ti_ = tt >> 5u;
    let max_s = (w2 << 16u) >> 16u;
    let max_t = w2 >> 16u;
    let mask_s = (w0 >> 8u) & 15u;
    let ms = ((w0 >> 17u) & 1u) != 0u;
    let cs = ((w0 >> 16u) & 1u) != 0u;
    let mask_t = (w0 >> 12u) & 15u;
    let mt = ((w0 >> 19u) & 1u) != 0u;
    let ct = ((w0 >> 18u) & 1u) != 0u;
    let base = w3 & 0xFFFu;
    let line = (w3 >> 12u) & 0xFFFu;
    let pal = (w3 >> 24u) & 15u;
    // Hauteurs autour de la case (si, ti) (4 × 4 sans les coins), pentes centrées à ses quatre coins,
    // mêlées selon la position dans la case : pente continue (sans marches d'un texel à l'autre).
    var h: array<f32, 16>;
    for (var b = 0; b < 4; b++) {
        for (var a = 0; a < 4; a++) {
            if (a == 0 || a == 3) && (b == 0 || b == 3) {
                continue;
            }
            let su = u32(wrap(si_ - 1 + a, mask_s, ms, cs, max_s));
            let tu = u32(wrap(ti_ - 1 + b, mask_t, mt, ct, max_t));
            h[b * 4 + a] = tex_lum(texel(s, kind, base, line, pal, su, tu));
        }
    }
    let g00 = vec2<f32>(h[6] - h[4], h[9] - h[1]);
    let g10 = vec2<f32>(h[7] - h[5], h[10] - h[2]);
    let g01 = vec2<f32>(h[10] - h[8], h[13] - h[5]);
    let g11 = vec2<f32>(h[11] - h[9], h[14] - h[6]);
    let fs = f32(ss & 31) / 32.0;
    let ft = f32(tt & 31) / 32.0;
    return mix(mix(g00, g10, fs), mix(g01, g11, fs), ft) * 0.5;
}

// Facteur d'éclairage du relief : normale tirée de la pente (espace de la texture), orientée à l'écran par
// les dérivées des coordonnées de texture (j : ds/dx, ds/dy, dt/dx, dt/dy), éclairée par la lumière du jeu
// (l : direction dans la caméra, y en haut ; part dirigée), rapportée à une surface plate face à la caméra.
fn relief(g: vec2<f32>, j: vec4<f32>, l: vec4<f32>) -> f32 {
    let det = j.x * j.w - j.y * j.z;
    if abs(det) < 1e-12 {
        return 1.0;
    }
    // Directions à l'écran où s et t croissent (colonnes de l'inverse de j), y vers le bas.
    let es = vec2<f32>(j.w, -j.z) / det;
    let et = vec2<f32>(-j.y, j.x) / det;
    let ls_ = length(es);
    let lt_ = length(et);
    if ls_ < 1e-12 || lt_ < 1e-12 {
        return 1.0;
    }
    let k = 2.5;
    let d = -k * (g.x * es / ls_ + g.y * et / lt_);
    let n = normalize(vec3<f32>(d.x, -d.y, 1.0));
    let amb = 1.0 - l.w;
    let flat_ = max(l.w * max(l.z, 0.0) + amb, 0.05);
    return clamp((l.w * max(dot(n, l.xyz), 0.0) + amb) / flat_, 0.5, 1.5);
}

// --- Combineur et mélangeur ---

fn sc(s: u32, i: u32) -> vec4<i32> {
    return vec4<i32>(si(s, i), si(s, i + 1u), si(s, i + 2u), si(s, i + 3u));
}

fn common_in(s: u32, i: u32, combined: vec4<i32>, shade: vec4<i32>, t0: vec4<i32>, t1: vec4<i32>) -> vec4<i32> {
    switch i {
        case 0u: { return combined; }
        case 1u: { return t0; }
        case 2u: { return t1; }
        case 3u: { return sc(s, 20u); }
        case 4u: { return shade; }
        case 5u: { return sc(s, 24u); }
        default: {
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
    let sa_r = cc(o);
    let sb_r = cc(o + 1u);
    let mul_r = cc(o + 2u);
    let add_r = cc(o + 3u);
    let sa_a = cc(o + 4u);
    let sb_a = cc(o + 5u);
    let mul_a = cc(o + 6u);
    let add_a = cc(o + 7u);
    var a = vec4<i32>(0);
    if sa_r == 6u {
        a = vec4<i32>(255);
    } else if sa_r != 7u {
        a = common_in(s, sa_r, combined, shade, t0, t1);
    }
    let b = common_in(s, sb_r, combined, shade, t0, t1);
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
        default: { m = common_in(s, mul_r, combined, shade, t0, t1); }
    }
    var d = vec4<i32>(0);
    if add_r == 6u {
        d = vec4<i32>(255);
    } else if add_r != 7u {
        d = common_in(s, add_r, combined, shade, t0, t1);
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
// Pixel lu dans l'arène seulement quand une primitive le couvre (beaucoup de fils n'en ont aucune).
var<private> loaded: bool;
var<private> lci: u32;
var<private> lzi: u32;

fn ld() {
    if HW {
        return;
    }
    if !loaded {
        loaded = true;
        col = arena[lci];
        if has_z {
            zv = arena[lzi];
        }
    }
}

fn bpp32() -> bool { return par(2u) != 0u; }

fn read_color() -> vec4<i32> {
    if bpp32() {
        return vec4<i32>(i32(col >> 24u), i32((col >> 16u) & 0xFFu), i32((col >> 8u) & 0xFFu), i32(col & 0xFFu));
    }
    return from5551(col);
}

// Sortie du rasteriseur matériel : couleur, poids de la couleur face à l'image (mélange fait par les unités
// fixes : couleur · poids + image · (1 − poids)), pixel écrit.
var<private> hw_c: vec4<i32>;
var<private> hw_w: f32;
var<private> hw_ok: bool;

fn write_color(c: vec4<i32>) {
    if HW {
        hw_c = c;
        hw_w = 1.0;
        hw_ok = true;
        return;
    }
    if bpp32() {
        let q = vec4<u32>(clamp(c, vec4<i32>(0), vec4<i32>(255)));
        col = (q.x << 24u) | (q.y << 16u) | (q.z << 8u) | q.w;
    } else {
        col = to5551(c);
    }
    ctouch = true;
}

fn z_test(s: u32, z: u32) -> bool {
    if HW {
        return true;
    }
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

// Pixel caché (comparaison de profondeur ratée, sans rien changer) : testé avant les textures et le
// combineur, qui ne servent alors à rien (le pixel est rejeté quoi qu'il arrive).
fn z_hidden(s: u32, z_in: u32) -> bool {
    if HW {
        return false;
    }
    let m = mlo(s);
    if (m & (1u << 4u)) == 0u || !has_z {
        return false;
    }
    var z = z_in;
    if (m & (1u << 2u)) != 0u {
        z = su(s, 18u) << 3u;
    }
    let old = zv & 0xFFFFu;
    let zz = min(z >> 2u, 0xFFFFu);
    if ((m >> 10u) & 3u) == 3u {
        return !(zz <= old + 64u && zz + 64u >= old);
    }
    return zz > old;
}

// Mélange d'un cycle avec l'image inconnue (unités fixes) : couleur et poids de la part qui ne vient pas de
// l'image ; l'alpha de l'image (couverture) compte pour 255.
fn hw_blend(s: u32, cycle: u32, pix: vec4<i32>, shade_a: i32) {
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
        case 1u: { b = 255; }
        case 2u: { b = 255; }
        default: { b = 0; }
    }
    hw_ok = true;
    if p_sel == 1u && m_sel == 1u {
        hw_c = pix;
        hw_w = 0.0;
        return;
    }
    if p_sel != 1u && m_sel != 1u {
        hw_c = blend_pixel(s, cycle, pix, vec4<i32>(0, 0, 0, 255), shade_a);
        hw_w = 1.0;
        return;
    }
    // Une part vient de l'image : l'autre (P ou M) avec son poids, comme blend_pixel (cas extrêmes compris).
    let own = select(blend_col(s, m_sel, pix, pix), blend_col(s, p_sel, pix, pix), m_sel == 1u);
    let wo = select(b, a, m_sel == 1u);
    let wm = select(a, b, m_sel == 1u);
    hw_c = vec4<i32>(own.xyz, pix.w);
    if wo + wm == 0 {
        hw_w = 1.0;
    } else {
        hw_w = f32(wo) / f32(wo + wm);
    }
}

fn hw_shade(s: u32, c: vec4<i32>, shade_a: i32) {
    let m = mlo(s);
    let two = cycle_type(s) == 1u;
    let force_blend = (m & (1u << 14u)) != 0u;
    if force_blend {
        if two {
            // Premier cycle sans l'image (brouillard en général), second avec.
            let b = blend_pixel(s, 0u, c, vec4<i32>(0, 0, 0, 255), shade_a);
            hw_blend(s, 1u, b, shade_a);
        } else {
            hw_blend(s, 0u, c, shade_a);
        }
        return;
    }
    if two {
        if blend_reads_mem(s, 0u) {
            hw_blend(s, 0u, c, shade_a);
        } else {
            let b = blend_pixel(s, 0u, c, vec4<i32>(0, 0, 0, 255), shade_a);
            hw_ok = true;
            hw_w = 1.0;
            switch (m >> 28u) & 3u {
                case 0u: { hw_c = b; }
                case 1u: { hw_c = b; hw_w = 0.0; }
                case 2u: { hw_c = vec4<i32>(sc(s, 32u).xyz, b.w); }
                default: { hw_c = vec4<i32>(sc(s, 28u).xyz, b.w); }
            }
        }
        return;
    }
    if ((m >> 30u) & 3u) == 3u {
        hw_blend(s, 0u, c, shade_a);
        return;
    }
    write_color(c);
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
    if HW {
        hw_shade(s, c, shade.w);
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
            let v = cc(c * 8u + k);
            t0 = t0 || v == 1u || (k == 2u && v == 8u);
            t1 = t1 || v == 2u || (k == 2u && v == 9u);
        }
        for (var k = 4u; k < 8u; k++) {
            let v = cc(c * 8u + k);
            t0 = t0 || v == 1u;
            t1 = t1 || v == 2u;
        }
    }
    return vec2<bool>(t0, t1);
}

// Attribut i (0-3 couleur, 4-6 s t w, 7 z) : (valeur, pente en x, pente le long du bord).
// Rasteriseur matériel : attributs 0 à 6 interpolés par le matériel (voir rdp_gpu_hw.wgsl).
var<private> hw_attr: array<f32, 7>;

fn attr(p: u32, i: u32, dx: f32, dy: f32) -> f32 {
    if HW && i < 7u {
        return hw_attr[i];
    }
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
    let kind = PKIND;
    // Drapeaux du programme (couleur, texture, profondeur) ; côté gauche et tuile de la primitive.
    let flags = (pu(p, 1u) & ~7u) | PFLAGS;
    // Découpe ∩ rectangle englobant, en pixels fins (calculés une fois par envoi).
    if !HW && (x < pi(p, 48u) || y < pi(p, 49u) || x >= pi(p, 50u) || y >= pi(p, 51u)) {
        return;
    }
    let s = pu(p, 2u);
    snap = pu(p, 3u);
    if kind == 0u {
        // Triangle.
        let kf = f32(k);
        let yh = pf(p, 4u);
        let ym = pf(p, 5u);
        let yl = pf(p, 6u);
        let y_top = pf(p, 7u);
        // k puissance de deux : multiplier par 1/k donne exactement la division (bien plus rapide).
        let pow2 = (k & (k - 1)) == 0;
        let ik = 1.0 / kf;
        let xh = pf(p, 8u);
        let dxhdy = pf(p, 9u);
        // Couverture (le rasteriseur matériel la fait lui-même).
        if !HW {
            var yc = (f32(y) + 0.5) * ik;
            if !pow2 {
                yc = (f32(y) + 0.5) / kf;
            }
            if yc < yh || yc >= yl {
                return;
            }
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
        }
        ld();
        var fy = f32(y) * ik;
        var fx = f32(x) * ik;
        if !pow2 {
            fy = f32(y) / kf;
            fx = f32(x) / kf;
        }
        let dy = fy - y_top;
        let dx = fx - (xh + dxhdy * dy);
        var z = 0u;
        if (flags & 4u) != 0u {
            z = min(u32(max(attr(p, 7u, dx, dy) * 8.0, 0.0)), 0x3FFFFu);
        }
        if z_hidden(s, z) {
            return;
        }
        var shade = vec4<i32>(0);
        if (flags & 1u) != 0u {
            shade = clamp(vec4<i32>(i32(attr(p, 0u, dx, dy)), i32(attr(p, 1u, dx, dy)), i32(attr(p, 2u, dx, dy)), i32(attr(p, 3u, dx, dy))), vec4<i32>(0), vec4<i32>(255));
        }
        var t0 = vec4<i32>(0);
        rh_ok = false;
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
                t0 = tex_sample(s, tile, KIND0, i32(ts), i32(tt));
            }
            // Relief des textures : couleur éclairée par le jeu (ombrage) modulée par la normale de la texture.
            // Orientation de la texture à l'écran : dérivées de s/w et t/w (quotient ; le facteur 1/w ne
            // change pas les directions) ; pente : celle de la case bilinéaire déjà lue, sinon les texels voisins.
            if (PFLAGS & 33u) == 33u && use_t.x {
                var j = vec4<f32>(pf(p, 27u), pf(p, 28u), pf(p, 30u), pf(p, 31u));
                if ((mhi(s) >> 19u) & 1u) != 0u {
                    let w = attr(p, 6u, dx, dy);
                    if abs(w) > 1e-6 {
                        let sw = attr(p, 4u, dx, dy) / w;
                        let tw = attr(p, 5u, dx, dy) / w;
                        let wx = pf(p, 33u);
                        let wy = pf(p, 34u);
                        j = vec4<f32>(j.x - sw * wx, j.y - sw * wy, j.z - tw * wx, j.w - tw * wy);
                    }
                }
                var g: vec2<f32>;
                if rh_ok {
                    g = rg;
                } else {
                    g = tex_grad(s, tile, KIND0, i32(ts), i32(tt));
                }
                let f = relief(g, j, vec4<f32>(pf(p, 38u), pf(p, 39u), pf(p, 40u), pf(p, 41u)));
                shade = vec4<i32>(clamp(vec3<i32>(vec3<f32>(shade.xyz) * f), vec3<i32>(0), vec3<i32>(255)), shade.w);
            }
            if use_t.y {
                t1 = tex_sample(s, (tile + 1u) & 7u, KIND1, i32(ts), i32(tt));
            }
        }
        shade_pixel(s, shade, t0, t1, z);
        return;
    }
    // Rectangles : bornes en pixels de la surface.
    let x0 = pi(p, 38u);
    let y0 = pi(p, 39u);
    let x1 = pi(p, 40u);
    let y1 = pi(p, 41u);
    if !HW && (x < x0 || x >= x1 || y < y0 || y >= y1) {
        return;
    }
    ld();
    if kind == 2u {
        // Remplissage.
        if cycle_type(s) == 3u {
            let fc = su(s, 36u);
            if HW {
                if bpp32() {
                    write_color(vec4<i32>(i32(fc >> 24u), i32((fc >> 16u) & 0xFFu), i32((fc >> 8u) & 0xFFu), i32(fc & 0xFFu)));
                } else {
                    write_color(from5551(select(fc & 0xFFFFu, fc >> 16u, ((x / k) & 1) == 0)));
                }
                return;
            }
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
    if cycle_type(s) != 2u && z_hidden(s, su(s, 18u) << 3u) {
        return;
    }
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
    let lisse = (PFLAGS & 64u) != 0u;
    let xbrz = (PFLAGS & 128u) != 0u;
    if lisse {
        // Lissage des images 2D : position dans la texture au centre de chaque pixel fin, au 1/32 de texel.
        // Bilinéaire : centres des pixels natifs sur les texels comme sur la console ; xBRZ : texel
        // couvrant le pixel natif, position dans le texel.
        let kf = f32(k);
        let o = select(0.5, 0.0, xbrz);
        let px = (f32(dx) + 0.5) / kf - o;
        let py = (f32(dy) + 0.5) / kf - o;
        ts = s0 + i32(floor(f32(dsdx) * px / 32.0));
        tt = t0_ + i32(floor(f32(dtdy) * py / 32.0));
        if (flags & 16u) != 0u {
            ts = s0 + i32(floor(f32(dsdx) * py / 32.0));
            tt = t0_ + i32(floor(f32(dtdy) * px / 32.0));
        }
    }
    let tile = (flags >> 8u) & 7u;
    var tex0: vec4<i32>;
    if xbrz {
        tex0 = tex_sample_hires(s, tile, ts, tt, pu(p, 46u), pu(p, 47u));
    } else if lisse {
        tex0 = tex_sample_smooth(s, tile, KIND0, ts, tt);
    } else {
        tex0 = tex_sample(s, tile, KIND0, ts, tt);
    }
    if cycle_type(s) == 2u {
        // Comparaison d'alpha : bord lissé coupé à mi-hauteur de l'alpha.
        if (mlo(s) & 1u) != 0u && (tex0.w == 0 || (lisse && tex0.w < 128)) {
            return;
        }
        write_color(tex0);
        return;
    }
    var tex1 = vec4<i32>(0);
    if tex_use(s).y {
        if lisse {
            tex1 = tex_sample_smooth(s, (tile + 1u) & 7u, KIND1, ts, tt);
        } else {
            tex1 = tex_sample(s, (tile + 1u) & 7u, KIND1, ts, tt);
        }
    }
    shade_pixel(s, vec4<i32>(0), tex0, tex1, su(s, 18u) << 3u);
}

fn mark(i: u32) {
    atomicOr(&touched[i >> 5u], 1u << (i & 31u));
}

// Une suite de primitives du même programme : groupes sur le rectangle de tuiles de la suite (origine
// en tuiles : paramètres 13 et 14, largeur : 7) ; listes des tuiles à partir du mot 15 de `bins`.
@compute @workgroup_size(8, 16)
fn raster(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    // Un fil par pixel fin, groupes de 8 × 16 pixels fins (des fils voisins touchent des pixels voisins :
    // accès groupés à la mémoire ; plus rapide que 8 × 8 sur l'Adreno 650, 16 de large bien plus lent).
    // Tuile (8 × 8 pixels natifs) de chaque fil : un groupe en couvre deux en hauteur quand k = 1.
    let k = par(4u);
    let x = (wg.x + par(13u) * k) * 8u + l.x;
    let y = wg.y * 16u + l.y + par(14u) * k * 8u;
    let stride = par(1u);
    if x >= par(5u) * k || y >= par(6u) * k {
        return;
    }
    let tr = y / (8u * k) - par(14u);
    if tr >= par(8u) {
        return;
    }
    let tile = par(15u) + tr * par(7u) + wg.x / k;
    let start = bins[tile];
    let end = bins[tile + 1u];
    if start == end {
        return;
    }
    let coff = par(0u);
    let zoff = par(3u);
    has_z = zoff != NONE;
    let ci = coff + y * stride + x;
    ctouch = false;
    ztouch = false;
    loaded = false;
    let zi = zoff + y * stride + x;
    lci = ci;
    lzi = zi;
    for (var e = start; e < end; e++) {
        prim(bins[e], i32(x), i32(y), i32(k));
    }
    // Pixel dessiné : drapeau dans le bit 16 du mot (images de 16 bits : couleur ou profondeur), sans
    // opération atomique ; images de 32 bits : bits « dessiné » à part.
    if ctouch {
        if bpp32() {
            arena[ci] = col;
            mark(ci);
        } else {
            arena[ci] = (col & 0xFFFFu) | 0x10000u;
        }
    }
    if ztouch {
        arena[zi] = (zv & 0xFFFFu) | 0x10000u;
    }
}

// Image native tirée de la haute résolution, lignes [paramètre 10, + paramètre 6) : pour chaque pixel
// natif, la valeur du premier de ses k × k pixels (16 bits : deux pixels par mot ; 32 bits : valeur et
// drapeau « un des pixels fins dessiné », bits effacés).
@compute @workgroup_size(64)
fn resolve(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = par(5u);
    let i = g.x + g.y * par(12u);
    let k = par(4u);
    let stride = par(1u);
    let off = par(0u);
    if !bpp32() {
        // 16 bits : deux pixels natifs par mot (valeur du premier pixel fin de chacun), sans drapeau : un
        // pixel que rien n'a dessiné depuis la dernière recopie vaut sa copie native, le processeur ne
        // réécrit que ceux qui en diffèrent (le bit 16 de l'arène, posé au dessin, n'est plus lu).
        let total = w * par(6u);
        let p0 = 2u * i;
        if p0 >= total {
            return;
        }
        var pair = 0u;
        for (var h = 0u; h < 2u; h++) {
            let p = p0 + h;
            if p < total {
                let nx = p % w;
                let ny = par(10u) + p / w;
                pair |= (arena[off + ny * k * stride + nx * k] & 0xFFFFu) << (16u * h);
            }
        }
        io[i] = pair;
        return;
    }
    if i >= w * par(6u) {
        return;
    }
    let nx = i % w;
    let ny = par(10u) + i / w;
    var hit = false;
    // Les k bits d'une ligne fine testés et effacés d'un coup (atomicAnd rend l'ancienne valeur) : k
    // opérations au lieu de 2k² (elles coûtaient ~10 % du temps à ×4 sur le téléphone).
    for (var sy = 0u; sy < k; sy++) {
        let b = off + (ny * k + sy) * stride + nx * k;
        let o = b & 31u;
        let n0 = min(k, 32u - o);
        let m0 = select((1u << n0) - 1u, 0xFFFFFFFFu, n0 == 32u) << o;
        if (atomicAnd(&touched[b >> 5u], ~m0) & m0) != 0u {
            hit = true;
        }
        if n0 < k {
            let m1 = (1u << (k - n0)) - 1u;
            if (atomicAnd(&touched[(b >> 5u) + 1u], ~m1) & m1) != 0u {
                hit = true;
            }
        }
    }
    let v = arena[off + ny * k * stride + nx * k];
    io[2u * i] = v;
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
    // Lignes reportées à partir de la ligne du paramètre 10.
    let ny = par(10u) + i / w;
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
