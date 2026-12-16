//! Nuanceurs Latte (R700) : décodage (`isa`), interpréteur de référence (`interp`), traduction par Cranelift (`jit`).
//! Quatre fils à la fois (un quadruplet de pixels, quatre sommets), masqués comme sur la puce.
pub mod interp;
pub mod isa;
pub mod jit;
#[cfg(test)]
mod tests;
pub mod wgsl;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::fmath;
use super::tex::{self, Bound, Sampler};

pub type V = [u32; 4];
pub const ONES: V = [u32::MAX; 4];

/// Ressources liées à une étape, figées au moment du dessin.
#[derive(Default)]
pub struct Binds {
    pub cfile: Vec<u32>,
    pub blocks: Vec<Vec<u32>>,
    pub tex: Vec<Option<Bound>>,
    pub samplers: Vec<Sampler>,
    /// Tampons lus par VFETCH : (adresse de l'hôte, octets, pas).
    pub buffers: Vec<(usize, u32, u32, [u32; 2])>,
    pub loops: Vec<u32>,
}
impl Binds {
    /// Comme neuf, en gardant les listes allouées.
    pub fn clear(&mut self) {
        self.cfile.clear();
        self.blocks.iter_mut().for_each(|b| b.clear());
        self.tex.clear();
        self.samplers.clear();
        self.buffers.clear();
        self.loops.clear();
    }
}

/// État d'exécution de quatre fils.
#[repr(C, align(16))]
pub struct Ctx {
    /// Registres : [registre][composante][fil].
    pub gpr: [[V; 4]; 128],
    pub pos: [[V; 4]; 4],
    pub param: [[V; 4]; 32],
    pub color: [[V; 4]; 8],
    pub depth: [V; 4],
    /// Fils actifs au départ ; fils tués.
    pub mask: V,
    pub killed: V,
    pub tin: [V; 4],
    pub tout: [V; 4],
    pub grad: [[V; 4]; 2],
    pub cfile: *const u32,
    pub blocks: [*const u32; 16],
    pub loops: *const u32,
    pub helpers: [usize; 8],
    pub binds: *const Binds,
    pub program: *const isa::Program,
    /// Anneaux (nuanceur de géométrie) : mots écrits par fil.
    pub ring: Vec<[V; 4]>,
    pub emitted: Vec<Emit>,
    /// VFETCH lit l'anneau (nuanceurs de géométrie et de recopie).
    pub ring_in: bool,
}

/// Sommet produit par un nuanceur de géométrie.
#[derive(Clone)]
pub struct Emit {
    pub mask: V,
    pub cut: bool,
    pub ring: Vec<[V; 4]>,
}

pub const H_TEX: usize = 0;
pub const H_MATH: usize = 1;
pub const H_VTX: usize = 2;
pub const H_EMIT: usize = 3;
pub const H_RING: usize = 4;

impl Ctx {
    pub fn new() -> Box<Ctx> {
        // SAFETY : que des entiers et des pointeurs, nuls au départ ; les vecteurs sont écrits ensuite.
        let mut c: Box<Ctx> = unsafe {
            let l = std::alloc::Layout::new::<Ctx>();
            let p = std::alloc::alloc_zeroed(l) as *mut Ctx;
            std::ptr::addr_of_mut!((*p).ring).write(Vec::new());
            std::ptr::addr_of_mut!((*p).emitted).write(Vec::new());
            Box::from_raw(p)
        };
        c.helpers = [h_tex as *const () as usize, h_math as *const () as usize, h_vtx as *const () as usize, h_emit as *const () as usize, h_ring as *const () as usize, 0, 0, 0];
        c
    }
    pub fn bind(&mut self, b: &Binds, p: &isa::Program) {
        self.binds = b;
        self.program = p;
        self.cfile = b.cfile.as_ptr();
        self.loops = b.loops.as_ptr();
        for (i, x) in b.blocks.iter().enumerate().take(16) {
            self.blocks[i] = x.as_ptr();
        }
    }
}

// --- Routines communes au code traduit et à l'interpréteur. ---

/// Échantillonnage : coordonnées dans `tin`, résultat dans `tout` (composantes de la texture, avant dst_sel).
unsafe extern "C" fn h_tex(c: *mut Ctx, index: u32) {
    let c = unsafe { &mut *c };
    let t = unsafe { (&(*c.program).texs)[index as usize] };
    tex_op(c, &t);
}
pub fn tex_op(c: &mut Ctx, t: &isa::Tex) {
    let b = unsafe { &*c.binds };
    // Cas le plus courant : image simple, filtre unique, sans décalage (même résultat que le chemin général).
    if matches!(t.op, 0x10 | 0x11 | 0x13) && t.off == [0; 3] && !t.raw[0] && !t.raw[1] {
        if let (Some(Some(x)), Some(s)) = (b.tex.get(t.resource as usize), b.samplers.get(t.sampler as usize)) {
            if s.min == s.mag && (s.mip == 0 || x.tex.levels.len() == 1) {
                let (u, v) = (c.tin[0].map(f32::from_bits), c.tin[1].map(f32::from_bits));
                if let Some(o) = x.sample_fast(s, &u, &v, 0.0) {
                    c.tout = o.map(|v| v.map(f32::to_bits));
                    return;
                }
            }
        }
    }
    let f: [[f32; 4]; 4] = std::array::from_fn(|i| c.tin[i].map(f32::from_bits));
    let raw = [t.raw[0], t.raw[1], t.raw[2]];
    let put = |c: &mut Ctx, k: usize, v: [f32; 4]| {
        for i in 0..4 {
            c.tout[i][k] = v[i].to_bits();
        }
    };
    if t.op == 0x0B || t.op == 0x0C {
        c.grad[(t.op - 0x0B) as usize] = c.tin;
        return;
    }
    if t.op == tex::OP_GRAD_H || t.op == tex::OP_GRAD_V {
        for i in 0..4 {
            let d = |a: usize, b: usize| (f[i][b] - f[i][a]).to_bits();
            c.tout[i] = if t.op == tex::OP_GRAD_H { [d(0, 1), d(0, 1), d(2, 3), d(2, 3)] } else { [d(0, 2), d(1, 3), d(0, 2), d(1, 3)] };
        }
        return;
    }
    let Some(Some(x)) = b.tex.get(t.resource as usize) else {
        // Texture absente : noir opaque.
        for k in 0..4 {
            put(c, k, [0.0, 0.0, 0.0, 1.0]);
        }
        return;
    };
    let smp = b.samplers.get(t.sampler as usize).copied().unwrap_or_default();
    let off = t.off.map(|v| v as f32 * 0.5);
    match t.op {
        tex::OP_LD => {
            for k in 0..4 {
                let v = x.load([c.tin[0][k] as i32 + t.off[0] / 2, c.tin[1][k] as i32 + t.off[1] / 2, c.tin[2][k] as i32, c.tin[3][k] as i32]);
                put(c, k, v);
            }
        }
        tex::OP_RESINFO => {
            let lv = &x.tex.levels;
            for k in 0..4 {
                let l = &lv[(c.tin[0][k] as usize).min(lv.len() - 1)];
                for (i, v) in [l.w, l.h, l.d, lv.len() as u32].into_iter().enumerate() {
                    c.tout[i][k] = v;
                }
            }
        }
        tex::OP_GET_LOD => {
            let l = x.quad_lod(&f, raw, None);
            for k in 0..4 {
                put(c, k, [l[k].max(0.0), l[k], 0.0, 0.0]);
            }
        }
        tex::OP_FETCH4 => {
            for k in 0..4 {
                let v = x.fetch4(&smp, [f[0][k], f[1][k], f[2][k]], raw, off);
                put(c, k, v);
            }
        }
        _ => {
            // SAMPLE, _L, _LB, _LZ, _G, _G_L, _G_LB, _G_LZ ; +8 : comparaison de profondeur.
            let kind = t.op & 7;
            let mut lod = match kind {
                1 | 5 => f[3],
                3 | 7 => [0.0; 4],
                4 | 6 => {
                    let g: [[[f32; 4]; 3]; 2] = std::array::from_fn(|d| std::array::from_fn(|i| c.grad[d][i].map(f32::from_bits)));
                    x.quad_lod(&f, raw, Some(&g))
                }
                // Sans mipmaps et sans différence entre les deux filtres, la LOD ne change rien.
                _ if (smp.mip == 0 || x.tex.levels.len() == 1) && smp.min == smp.mag => [0.0; 4],
                _ => x.quad_lod(&f, raw, None),
            };
            if matches!(kind, 0 | 1 | 3) && t.op & 8 == 0 && t.off == [0; 3] && !raw[0] && !raw[1] && (kind != 1 || lod == [lod[0]; 4]) {
                let l = if kind == 0 { lod[0] + t.bias as f32 / 16.0 + smp.lod[2] } else { lod[0] };
                if let Some(o) = x.sample_fast(&smp, &f[0], &f[1], l) {
                    c.tout = o.map(|v| v.map(f32::to_bits));
                    return;
                }
            }
            for k in 0..4 {
                if matches!(kind, 2 | 6) {
                    lod[k] += f[3][k];
                }
                if kind & 3 != 3 {
                    lod[k] += t.bias as f32 / 16.0 + smp.lod[2];
                }
            }
            for k in 0..4 {
                // La référence de comparaison est la quatrième coordonnée (la LOD prend alors sa place en _L et _LB).
                let cmp = (t.op & 8 != 0).then(|| f[3][k]);
                let v = x.sample(&smp, [f[0][k], f[1][k], f[2][k]], raw, off, lod[k], cmp);
                put(c, k, v);
            }
        }
    }
}

/// Fonctions transcendantes : opération R700, argument dans tin[0], résultat dans tout[0].
unsafe extern "C" fn h_math(c: *mut Ctx, op: u32) {
    let c = unsafe { &mut *c };
    for k in 0..4 {
        c.tout[0][k] = math(op, c.tin[0][k], c.tin[1][k]);
    }
}
pub fn math(op: u32, a: u32, b: u32) -> u32 {
    let x = f32::from_bits(a);
    let y = f32::from_bits(b);
    let clamp = |v: f32| if v == f32::INFINITY { f32::MAX } else if v == f32::NEG_INFINITY { f32::MIN } else { v };
    match op {
        0x61 => (fmath::exp2(x as f64) as f32).to_bits(),
        0x62 => clamp(fmath::log2(x as f64) as f32).to_bits(),
        0x63 => (fmath::log2(x as f64) as f32).to_bits(),
        0x64 => clamp(1.0 / x).to_bits(),
        0x65 => {
            let r = 1.0 / x;
            (if r.is_infinite() { 0f32.copysign(r) } else { r }).to_bits()
        }
        0x66 => (1.0 / x).to_bits(),
        0x67 => clamp(1.0 / x.sqrt()).to_bits(),
        0x68 => {
            let r = 1.0 / x.sqrt();
            (if r.is_infinite() { 0f32.copysign(r) } else { r }).to_bits()
        }
        0x69 => (1.0 / x.sqrt()).to_bits(),
        0x6A => x.sqrt().to_bits(),
        0x6E => (fmath::sin(x as f64) as f32).to_bits(),
        0x6F => (fmath::cos(x as f64) as f32).to_bits(),
        0x6B => (x as i32) as u32,
        0x79 => x as u32,
        0x6C => (a as i32 as f32).to_bits(),
        0x6D => (a as f32).to_bits(),
        0x70 => ((a as i32) >> (b & 31)) as u32,
        0x71 => a >> (b & 31),
        0x72 => a << (b & 31),
        0x73 | 0x75 => a.wrapping_mul(b),
        0x74 => ((a as i32 as i64 * b as i32 as i64) >> 32) as u32,
        0x76 => ((a as u64 * b as u64) >> 32) as u32,
        0x77 => if a == 0 { 0 } else { (0x1_0000_0000i64 / a as i32 as i64) as u32 },
        0x78 => if a == 0 { u32::MAX } else { ((1u64 << 32) / a as u64) as u32 },
        // MOVA, MOVA_FLOOR, MOVA_INT, MOVA_GPR_INT : indice de 9 bits signé.
        0x15 | 0x16 => {
            let f = if op == 0x16 { x.floor() } else { (x + 0.5).floor() };
            let f = if f >= -256.0 { f } else { -256.0 };
            (if f > 255.0 { -256.0 } else { f }) as i32 as u32
        }
        _ => y.to_bits(),
    }
}
/// VFETCH : index dans tin[0] ; résultat dans tout.
unsafe extern "C" fn h_vtx(c: *mut Ctx, cf: u32, i: u32) {
    let c = unsafe { &mut *c };
    let v = match unsafe { &(&(*c.program).cf)[cf as usize] } {
        isa::Cf::Fetch(v) => match &v[i as usize] {
            isa::Fetch::Vtx(v) => *v,
            _ => return,
        },
        _ => return,
    };
    vtx_op(c, &v);
}
/// Octet sans signe → [0, 1], arrondi comme `tex::unpack`.
static U8N: [f32; 256] = {
    let mut t = [0.0; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = (i as f64 / 255.0) as f32;
        i += 1;
    }
    t
};
/// Élément d'un tampon de sommets : octets remis en petit-boutiste selon l'échange demandé.
pub fn vertex_element(p: &[u8], fmt: u32, num: u32, signed: bool, endian: u32) -> [f32; 4] {
    // Formats de presque tous les sommets (même résultat que le chemin général) : flottants de 32 bits et
    // octets de couleur, en gros-boutiste.
    if endian == 2 {
        let n = match fmt {
            30 => 2,
            48 => 3,
            35 => 4,
            26 if num == 0 && !signed && p.len() >= 4 => return [U8N[p[3] as usize], U8N[p[2] as usize], U8N[p[1] as usize], U8N[p[0] as usize]],
            _ => 0,
        };
        if n != 0 && p.len() >= 4 * n {
            let mut o = [0.0, 0.0, 0.0, 1.0];
            for (o, b) in o[..n].iter_mut().zip(p.chunks_exact(4)) {
                *o = f32::from_be_bytes([b[0], b[1], b[2], b[3]]);
            }
            return o;
        }
    }
    vertex_element_any(p, fmt, num, signed, endian)
}
fn vertex_element_any(p: &[u8], fmt: u32, num: u32, signed: bool, endian: u32) -> [f32; 4] {
    let n = (tex::bpp(fmt).0 / 8) as usize;
    let mut b = [0u8; 16];
    let n = n.min(p.len()).min(16);
    b[..n].copy_from_slice(&p[..n]);
    match endian {
        1 => b.chunks_exact_mut(2).for_each(|c| c.swap(0, 1)),
        2 => b.chunks_exact_mut(4).for_each(|c| c.reverse()),
        _ => {}
    }
    let ty = match (num, signed) {
        (0, false) => tex::UNORM,
        (0, true) => tex::SNORM,
        (1, false) => tex::UINT,
        (1, true) => tex::SINT,
        (_, false) => tex::USCALED,
        _ => tex::SSCALED,
    };
    tex::unpack(fmt, ty, &b[..n])
}
pub fn vtx_op(c: &mut Ctx, v: &isa::Vtx) {
    let b = unsafe { &*c.binds };
    let one = if v.num == 1 { 1 } else { 1f32.to_bits() };
    for k in 0..4 {
        let mut o = [0, 0, 0, one];
        // Tampon en anneau (nuanceur de géométrie) : décalage en octets donné par le registre.
        if c.ring_in {
            let at = (c.tin[0][k].wrapping_add(v.offset) / 4) as usize;
            for (i, x) in o.iter_mut().enumerate() {
                let q = at + i;
                *x = c.ring.get(q / 4).map_or(0, |r| r[q % 4][k]);
            }
        } else if let Some(&(p, n, stride, fld)) = b.buffers.get(v.buffer as usize) {
            let (fmt, num, signed, endian) = if v.const_fields { (fld[0] & 63, fld[0] >> 6 & 3, fld[0] >> 8 & 1 != 0, fld[1]) } else { (v.format, v.num, v.signed, v.endian) };
            let at = c.tin[0][k] as u64 * stride as u64 + v.offset as u64;
            let len = (tex::bpp(fmt).0 / 8) as u64;
            if p != 0 && at + len <= n as u64 {
                let s = unsafe { std::slice::from_raw_parts((p + at as usize) as *const u8, len as usize) };
                o = vertex_element(s, fmt, num, signed, endian).map(f32::to_bits);
            }
        }
        for i in 0..4 {
            c.tout[i][k] = o[i];
        }
    }
}

/// Écriture d'un registre dans l'anneau : base en mots de 4, tin : valeurs, tin déjà masquées par `mask`.
unsafe extern "C" fn h_ring(c: *mut Ctx, at: u32, mask: u32) {
    let c = unsafe { &mut *c };
    ring_op(c, at, mask);
}
pub fn ring_op(c: &mut Ctx, at: u32, mask: u32) {
    let at = at as usize;
    if at > 4096 {
        return;
    }
    if c.ring.len() <= at {
        c.ring.resize(at + 1, [[0; 4]; 4]);
    }
    for i in 0..4 {
        if mask >> i & 1 != 0 {
            c.ring[at][i] = c.tin[i];
        }
    }
}
unsafe extern "C" fn h_emit(c: *mut Ctx, flags: u32) {
    let c = unsafe { &mut *c };
    emit_op(c, flags & 1 != 0, flags & 2 != 0, c.tin[0]);
}
pub fn emit_op(c: &mut Ctx, cut: bool, emit: bool, mask: V) {
    if c.emitted.len() < 4096 {
        let ring = if emit { c.ring.clone() } else { Vec::new() };
        c.emitted.push(Emit { mask, cut, ring });
    }
}

pub type Fn = unsafe extern "C" fn(*mut Ctx);

/// Nuanceur prêt à tourner.
pub struct Shader {
    pub program: isa::Program,
    /// Somme du microcode.
    pub hash: u64,
    pub f: Fn,
}
unsafe impl Send for Shader {}
unsafe impl Sync for Shader {}

impl Shader {
    pub fn run(&self, c: &mut Ctx) {
        // SAFETY : code produit par le traducteur pour ce programme.
        unsafe { (self.f)(c) }
    }
}

/// Nuanceurs traduits, par contenu ; code gardé dans le dossier du jeu.
pub struct Cache {
    jit: crate::jit::Jit,
    map: HashMap<u64, Arc<Shader>>,
    code: HashMap<u64, Vec<u8>>,
    saved: HashMap<u64, Vec<u8>>,
    dir: Option<PathBuf>,
    pub compiled: u64,
    pub loaded: u64,
    pub unknown: Vec<String>,
    dirty: bool,
}

impl Cache {
    pub fn new(dir: Option<&Path>) -> Mutex<Cache> {
        let mut c = Cache { jit: crate::jit::Jit::new(dir, 0).expect("traducteur"), map: HashMap::new(), code: HashMap::new(), saved: HashMap::new(), dir: dir.map(Path::to_path_buf), compiled: 0, loaded: 0, unknown: Vec::new(), dirty: false };
        c.load();
        Mutex::new(c)
    }
    fn version() -> u64 {
        crate::jit::hash(include_str!("jit.rs").as_bytes()) ^ crate::jit::hash(include_str!("isa.rs").as_bytes()).rotate_left(1) ^ crate::jit::hash(include_str!("mod.rs").as_bytes()).rotate_left(2)
    }
    fn file(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(format!("latte-{}.bin", std::env::consts::ARCH)))
    }
    fn load(&mut self) {
        let Some(d) = self.file().and_then(|f| std::fs::read(f).ok()) else { return };
        if d.len() < 8 || d[..8] != Self::version().to_le_bytes() {
            return;
        }
        let mut at = 8;
        while at + 12 <= d.len() {
            let k = u64::from_le_bytes(d[at..at + 8].try_into().unwrap());
            let n = u32::from_le_bytes(d[at + 8..at + 12].try_into().unwrap()) as usize;
            at += 12;
            let Some(b) = d.get(at..at + n) else { break };
            self.saved.insert(k, b.to_vec());
            at += n;
        }
    }
    pub fn save(&mut self) {
        let Some(f) = self.file().filter(|_| self.dirty) else { return };
        let mut o = Self::version().to_le_bytes().to_vec();
        let mut all: Vec<_> = self.saved.iter().chain(self.code.iter()).collect();
        all.sort_by_key(|x| *x.0);
        all.dedup_by_key(|x| *x.0);
        for (k, b) in all {
            o.extend_from_slice(&k.to_le_bytes());
            o.extend_from_slice(&(b.len() as u32).to_le_bytes());
            o.extend_from_slice(b);
        }
        let t = f.with_extension("tmp");
        if std::fs::write(&t, o).is_ok() && std::fs::rename(&t, &f).is_ok() {
            self.dirty = false;
        }
    }
    /// Nuanceur d'après son microcode (petit-boutiste).
    pub fn get(&mut self, code: &[u8]) -> Result<Arc<Shader>, String> {
        let h = crate::jit::hash(code);
        if let Some(s) = self.map.get(&h) {
            return Ok(s.clone());
        }
        let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let program = isa::decode(&words, false);
        for u in &program.unknown {
            if !self.unknown.contains(u) {
                self.unknown.push(u.clone());
            }
        }
        let placed = self.saved.get(&h).and_then(|b| self.jit.place(b).ok());
        let f = match placed {
            Some(f) => {
                self.loaded += 1;
                f as usize
            }
            None => {
                let func = jit::build(&*self.jit.isa, &program, &mut self.unknown);
                let (f, b) = self.jit.compile_code(0, func)?;
                self.code.insert(h, b);
                self.dirty = true;
                self.compiled += 1;
                f as usize
            }
        };
        // SAFETY : fonction de type `Fn`.
        let s = Arc::new(Shader { program, hash: h, f: unsafe { std::mem::transmute::<usize, Fn>(f) } });
        self.map.insert(h, s.clone());
        Ok(s)
    }
}
