//! Lumières des jeux pour le relief des textures (normales tirées des textures, voir rdp_gpu.wgsl).
//!
//! Le RSP exécute le vrai microcode : les lumières n'existent que dans sa mémoire, et le RDP ne reçoit que
//! des couleurs déjà éclairées. Au lancement d'une tâche graphique, la display list est parcourue ici en
//! lecture seule (microcodes F3DEX2 / F3DZEX2 : Ocarina of Time…) pour suivre les lumières (G_MOVEMEM),
//! leur nombre (G_MOVEWORD) et la projection (G_MTX, qui porte la caméra). Les commandes que le microcode
//! transmet telles quelles au RDP (texture, combineur, couleurs…) sont notées avec la lumière du moment :
//! côté RDP, chaque commande reçue est retrouvée dans cette suite par sa valeur (les morceaux sautés par
//! le RSP, G_CULLDL, ne cassent pas la correspondance), ce qui donne la lumière des triangles qui suivent.

/// Lumière d'un triangle, dans l'espace de la caméra (x à droite, y en haut, z vers l'écran) : direction
/// vers la lumière (unitaire) et part de la lumière dirigée dans l'éclairage (0 : tout ambiant).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    pub dir: [f32; 3],
    pub strength: f32,
}

impl Light {
    /// Sur 64 bits (marqueur de la file du RDP) : x, y, z sur 16 bits signés, part sur 16 bits.
    pub fn pack(&self) -> u64 {
        let q = |v: f32| ((v.clamp(-1.0, 1.0) * 32767.0) as i16 as u16) as u64;
        q(self.dir[0]) << 48 | q(self.dir[1]) << 32 | q(self.dir[2]) << 16 | ((self.strength.clamp(0.0, 1.0) * 65535.0) as u64)
    }

    pub fn unpack(v: u64) -> Light {
        let d = |s: u32| ((v >> s) as u16 as i16) as f32 / 32767.0;
        Light { dir: [d(48), d(32), d(16)], strength: (v & 0xFFFF) as f32 / 65535.0 }
    }
}

/// Microcode reconnu dans les données de la tâche (texte « RSP Gfx ucode … »).
pub fn ucode_name(rdram: &[u8], data: u32, size: u32) -> Option<String> {
    let (a, n) = ((data & 0x00FF_FFFF) as usize, (size as usize).clamp(0, 0x2000));
    let s = rdram.get(a..a + n)?;
    let pat = b"RSP Gfx ucode ";
    let i = s.windows(pat.len()).position(|w| w == pat)?;
    let t = &s[i + pat.len()..];
    let e = t.iter().position(|&c| c == 0 || c == b'\n').unwrap_or(t.len().min(64));
    Some(String::from_utf8_lossy(&t[..e.min(64)]).into_owned())
}

/// Famille F3DEX2 (codes de commande 0xD3-0xFF pour le RSP, F3DEX2 / F3DZEX2 et dérivés).
pub fn is_f3dex2(name: &str) -> bool {
    (name.contains("F3DEX") || name.contains("F3DZEX") || name.contains("L3DEX")) && name.contains(" 2.")
}

/// Suite des commandes transmises au RDP par une tâche, avec la lumière de chacune ; curseur de
/// correspondance côté RDP.
#[derive(Default)]
pub struct Track {
    seq: Vec<(u64, u16)>,
    lights: Vec<Light>,
    cursor: usize,
    pub current: Option<u16>,
    pub stats: [u64; 4], // commandes cherchées, trouvées, changements de lumière, présentes n'importe où
    /// Positions de chaque mot dans la suite (croissantes).
    index: std::collections::HashMap<u64, Vec<u32>>,
}

/// Commandes RDP que F3DEX2 transmet telles quelles (numéro de commande du RDP, 6 bits).
fn passthrough(cmd: u32) -> bool {
    matches!(cmd, 0x30 | 0x32..=0x3F)
}

/// Clé de comparaison : images (0x3D-0x3F) sur les 24 bits bas de l'adresse (le microcode garde les bits
/// hauts de la base du segment, 0x80… : ils ne comptent pas pour le RDP).
fn key(word: u64) -> u64 {
    if matches!((word >> 56) & 0x3F, 0x3D..=0x3F) {
        word & !0xFF00_0000
    } else {
        word
    }
}

/// Matrice N64 (entiers puis fractions, 16 bits chacun, lignes) en flottants.
fn matrix(rdram: &[u8], a: usize) -> Option<[[f32; 4]; 4]> {
    let b = rdram.get(a..a + 64)?;
    let mut m = [[0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let k = (i * 4 + j) * 2;
            let hi = i16::from_be_bytes([b[k], b[k + 1]]) as i32;
            let lo = u16::from_be_bytes([b[32 + k], b[33 + k]]) as i32;
            m[i][j] = ((hi << 16) | lo) as f32 / 65536.0;
        }
    }
    Some(m)
}

fn mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut r = [[0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn norm(v: [f32; 3]) -> Option<[f32; 3]> {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (l > 1e-6).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

impl Track {
    /// Parcours de la display list de la tâche (adresse physique de `data`), microcode F3DEX2.
    pub fn walk(rdram: &[u8], data: u32) -> Track {
        let mask = rdram.len() - 1;
        let rd = |a: usize| -> u32 { u32::from_be_bytes([rdram[a & mask], rdram[(a + 1) & mask], rdram[(a + 2) & mask], rdram[(a + 3) & mask]]) };
        let mut seg = [0u32; 16];
        let phys = |seg: &[u32; 16], a: u32| -> usize { ((seg[((a >> 24) & 15) as usize].wrapping_add(a & 0x00FF_FFFF)) & 0x00FF_FFFF) as usize };
        let mut t = Track::default();
        let mut stack: Vec<usize> = Vec::new();
        let mut pc = (data & 0x00FF_FFFF) as usize;
        // Lumières (24 octets chacune à partir de 0 : lookat X, Y, puis L0…), nombre, projection.
        let mut lmem = [0u8; 24 * 10];
        let mut numl = 1usize;
        let mut proj = [[0f32; 4]; 4];
        let mut dirty = true;
        let mut cur: u16 = 0;
        for _ in 0..400_000 {
            let w0 = rd(pc);
            let w1 = rd(pc + 4);
            pc += 8;
            let op = w0 >> 24;
            match op {
                0xDE => {
                    // G_DL : appel (ou saut si « sans pile »).
                    if (w0 >> 16) & 0xFF == 0 {
                        if stack.len() >= 32 {
                            break;
                        }
                        stack.push(pc);
                    }
                    pc = phys(&seg, w1);
                }
                0xDF => match stack.pop() {
                    Some(r) => pc = r,
                    None => break,
                },
                0xDD => break, // autre microcode
                0xDB => {
                    // G_MOVEWORD : index (bits 16-23), décalage (0-15).
                    let (idx, ofs) = ((w0 >> 16) & 0xFF, w0 & 0xFFFF);
                    if idx == 6 {
                        seg[((ofs / 4) & 15) as usize] = w1 & 0x00FF_FFFF;
                    } else if idx == 2 {
                        numl = ((w1 / 24) as usize).clamp(0, 7);
                        dirty = true;
                    }
                }
                0xDC => {
                    // G_MOVEMEM : longueur, décalage (×8), index ; lumières : index 10.
                    let len = (((w0 >> 19) & 0x1F) as usize + 1) * 8;
                    let ofs = ((w0 >> 8) & 0xFF) as usize * 8;
                    if w0 & 0xFF == 10 {
                        let a = phys(&seg, w1);
                        for k in 0..len {
                            if ofs + k < lmem.len() {
                                lmem[ofs + k] = rdram[(a + k) & mask];
                            }
                        }
                        dirty = true;
                    }
                }
                0xDA => {
                    // G_MTX : projection seulement (bit 2) ; chargement (bit 1) ou produit.
                    let p = (w0 & 0xFF) ^ 1;
                    if p & 4 != 0 {
                        if let Some(m) = matrix(rdram, phys(&seg, w1)) {
                            proj = if p & 2 != 0 { m } else { mul(&m, &proj) };
                            dirty = true;
                        }
                    }
                }
                _ if op >= 0xE4 => {
                    let cmd = op & 0x3F;
                    if passthrough(cmd) {
                        if dirty {
                            dirty = false;
                            if let Some(l) = light(&lmem, numl, &proj) {
                                if t.lights.last() != Some(&l) && t.lights.len() < u16::MAX as usize {
                                    t.lights.push(l);
                                }
                            }
                            cur = t.lights.len().saturating_sub(1) as u16;
                        }
                        // Images : adresse segmentée dans la liste, physique pour le RDP.
                        let w1r = if matches!(cmd, 0x3D..=0x3F) { phys(&seg, w1) as u32 } else { w1 };
                        if !t.lights.is_empty() {
                            t.seq.push((key((w0 as u64) << 32 | w1r as u64), cur));
                        }
                    }
                }
                _ => {}
            }
        }
        t
    }

    /// Commande reçue par le RDP : retrouvée dans la suite ; rend la nouvelle lumière si elle change.
    pub fn on_command(&mut self, word: u64) -> Option<Light> {
        if !passthrough(((word >> 56) & 0x3F) as u32) || self.seq.is_empty() {
            return None;
        }
        self.stats[0] += 1;
        let word = key(word);
        if self.index.is_empty() {
            for (k, e) in self.seq.iter().enumerate() {
                self.index.entry(e.0).or_default().push(k as u32);
            }
        }
        // Position la plus proche après le curseur (64 au plus), sinon la plus proche de toutes : le RDP
        // reçoit les morceaux de la liste dans un autre ordre que le parcours.
        let pos = self.index.get(&word)?;
        self.stats[3] += 1;
        let c = self.cursor as u32;
        let i = pos.partition_point(|&p| p < c);
        let j = if i < pos.len() && pos[i] - c < 64 {
            pos[i] as usize
        } else {
            *pos.iter().min_by_key(|&&p| (p as i64 - c as i64).abs()).unwrap() as usize
        };
        self.stats[1] += 1;
        self.cursor = j + 1;
        let l = self.seq[j].1;
        if self.current != Some(l) {
            self.current = Some(l);
            self.stats[2] += 1;
            return self.lights.get(l as usize).copied();
        }
        None
    }

    pub fn len(&self) -> (usize, usize) {
        (self.seq.len(), self.lights.len())
    }
}

/// Lumière principale (L0, dirigée) dans l'espace de la caméra, et sa part face à l'ambiante (la lumière
/// qui suit les `numl` dirigées).
fn light(lmem: &[u8], numl: usize, proj: &[[f32; 4]; 4]) -> Option<Light> {
    if numl == 0 {
        return None;
    }
    let l0 = &lmem[48..64];
    let dir = norm([l0[8] as i8 as f32, l0[9] as i8 as f32, l0[10] as i8 as f32])?;
    let amb = &lmem[48 + numl * 24..48 + numl * 24 + 3];
    let lum = |c: &[u8]| c[0] as f32 * 0.3 + c[1] as f32 * 0.59 + c[2] as f32 * 0.11;
    let (ld, la) = (lum(&l0[0..3]), lum(amb));
    let strength = if ld + la > 0.0 { ld / (ld + la) } else { 0.0 };
    // Projection × caméra (vecteurs lignes) : colonnes 0 et 1 = axes x, y de la caméra (à un facteur près),
    // colonne 3 = −z de la caméra (w = −z).
    let col = |j: usize| norm([proj[0][j], proj[1][j], proj[2][j]]);
    let (ex, ey, ez) = (col(0)?, col(1)?, col(3).map(|v| [-v[0], -v[1], -v[2]])?);
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let d = norm([dot(dir, ex), dot(dir, ey), dot(dir, ez)])?;
    Some(Light { dir: d, strength })
}
