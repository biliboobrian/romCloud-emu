//! Oracles indépendants, hors du dépôt (fichiers publics donnés par des variables d'environnement) :
//! - ARM7_VIXL : vecteurs tirés des traces de VIXL (a.bin, a.vec, t.bin, t.vec) ;
//! - ARM7_ELF : programmes ARM autonomes (svc 1 : écrit r0, svc 0 : fin), sortie comparée au fichier `.ref` voisin.
use super::engine::Engine;
use super::tests::{Ram, BASE};
use super::*;

fn engines(size: u32) -> (Ram, Engine, Ram, Engine) {
    let (mut ra, mut rb) = (Ram::new(size), Ram::new(size));
    let a = Engine::new(ra.mem(), None).unwrap();
    let mut b = Engine::new(rb.mem(), None).unwrap();
    b.interp = true;
    (ra, a, rb, b)
}

#[test]
fn vixl() {
    let Ok(dir) = std::env::var("ARM7_VIXL") else { return };
    for (name, t) in [("a", 0u32), ("t", 1)] {
        let bin = std::fs::read(format!("{dir}/{name}.bin")).unwrap();
        let v = std::fs::read(format!("{dir}/{name}.vec")).unwrap();
        let (_ra, a, _rb, b) = engines(0x20_0000);
        let mut es = [a, b];
        const CODE: u32 = BASE + 0x4_0000;
        const BUF: u32 = BASE + 0x1_0000;
        for e in &mut es {
            e.cpu.mem.slice_mut(CODE, bin.len() as u32).copy_from_slice(&bin);
        }
        let mut at = 0;
        let mut u8_ = |v: &[u8]| {
            at += 1;
            v[at - 1]
        };
        let mut u32_ = |v: &[u8], f: &mut dyn FnMut(&[u8]) -> u8| u32::from_le_bytes([f(v), f(v), f(v), f(v)]);
        let n = u32_(&v, &mut u8_);
        let (mut rows, mut bad) = (0u64, 0u64);
        let mut forms = std::collections::BTreeSet::new();
        for _ in 0..n {
            let slot = u32_(&v, &mut u8_);
            let l = u8_(&v);
            let text: String = (0..l).map(|_| u8_(&v) as char).collect();
            forms.insert(text.split(' ').next().unwrap().to_string());
            let (rd, rn, rm, rs, mode, nf) = (u8_(&v), u8_(&v), u8_(&v), u8_(&v), u8_(&v), u8_(&v));
            let fields: Vec<(u8, u8, u8)> = (0..nf).map(|_| (u8_(&v), u8_(&v), u8_(&v))).collect();
            let count = u32_(&v, &mut u8_) as usize;
            let mut get = || -> Vec<u64> {
                let mut r = Vec::new();
                for &(_, w, k) in &fields {
                    for _ in 0..k {
                        let mut x = 0u64;
                        for i in 0..w {
                            x |= (u8_(&v) as u64) << (8 * i);
                        }
                        r.push(x);
                    }
                }
                r
            };
            let ins: Vec<Vec<u64>> = (0..count).map(|_| get()).collect();
            let outs: Vec<Vec<u64>> = (0..count).map(|_| get()).collect();
            let reg = |f: u8| match f {
                4 => rd,
                5 => rn,
                6 => rm,
                _ => rs,
            } as usize;
            for (x, y) in ins.iter().zip(&outs) {
                rows += 1;
                for (which, e) in es.iter_mut().enumerate() {
                    let mut s = Regs::new();
                    let mut k = 0;
                    for &(f, w, n) in &fields {
                        let v = x[k] as u32;
                        match f {
                            1 => s.set_nzcv(v),
                            2 => s.q = v >> 27 & 1,
                            3 => s.ge = v >> 16 & 15,
                            9 => s.fpscr = v & 0x07F7_9F9F,
                            8 => {
                                e.cpu.mem.w32(BUF, x[k + 1] as u32);
                            }
                            _ if w == 8 => s.d[reg(f)] = x[k],
                            _ => s.r[reg(f)] = v,
                        }
                        k += n as usize;
                    }
                    let mem = fields.iter().any(|f| f.0 == 8);
                    // Accès : base reculée du décalage, comme le banc d'essai de VIXL.
                    let mut back = 0u32;
                    if mem {
                        let m = e.cpu.mem;
                        let i = decode::decode(CODE + 16 * slot | t, 0, &|a| m.r16(a));
                        if let decode::Op::Mem { off, .. } = i.op {
                            back = match off {
                                decode::Off::Imm(i) => i as u32,
                                decode::Off::Reg(m, ty, n, sub) => {
                                    let v = interp::shift(s.r[m as usize], ty, n as u32, s.cf).0;
                                    if sub { v.wrapping_neg() } else { v }
                                }
                            };
                        }
                        s.r[rn as usize] = BUF.wrapping_sub(if mode == 2 { 0 } else { back });
                    }
                    s.r[15] = CODE + 16 * slot | t;
                    e.cpu.s = s;
                    e.cpu.left = 100;
                    e.cpu.event = 0;
                    e.cpu.faulted = 0;
                    e.run().unwrap();
                    let s = &e.cpu.s;
                    let mut ok = e.cpu.event == EV_SVC;
                    let mut k = 0;
                    let mut got = Vec::new();
                    for &(f, w, n) in &fields {
                        let v = match f {
                            1 => (s.apsr() & 0xF000_0000) as u64,
                            2 => (s.apsr() & 1 << 27) as u64,
                            3 => (s.apsr() & 0xF_0000) as u64,
                            9 => x[k],
                            8 => {
                                // Base rendue à son origine, comparée au tampon.
                                let b = s.r[rn as usize].wrapping_add(if mode == 2 { 0 } else { back });
                                got.push(b.wrapping_sub(BUF) as u64);
                                e.cpu.mem.r32(BUF) as u64
                            }
                            _ if w == 8 => s.d[reg(f)],
                            _ => s.r[reg(f)] as u64,
                        };
                        got.push(v);
                        k += n as usize;
                    }
                    let mut want = y.clone();
                    if let Some(p) = fields.iter().position(|f| f.0 == 9) {
                        want[p] = x[p];
                    }
                    ok &= got == want;
                    if !ok {
                        bad += 1;
                        if bad < 12 {
                            println!("{text} ({}) : entrée {x:x?} obtenu {got:x?} attendu {want:x?}", ["traduit", "interprété"][which]);
                        }
                    }
                }
            }
        }
        println!("VIXL {name} : {n} instructions ({} mnémoniques), {rows} lignes, {bad} écarts", forms.len());
        assert_eq!(bad, 0);
    }
}

/// Programme ELF autonome ; rend sa sortie.
pub fn run_elf(e: &mut Engine, d: &[u8], limit: u64) -> (String, u64) {
    let u16_ = |o: usize| u16::from_le_bytes([d[o], d[o + 1]]) as usize;
    let u32_ = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
    for i in 0..u16_(44) {
        let o = u32_(28) as usize + 32 * i;
        if u32_(o) == 1 {
            let (off, va, fs) = (u32_(o + 4) as usize, u32_(o + 8), u32_(o + 16) as usize);
            e.cpu.mem.slice_mut(va, fs as u32).copy_from_slice(&d[off..off + fs]);
        }
    }
    e.cpu.s = Regs::new();
    e.cpu.s.r[15] = u32_(24);
    e.cpu.s.r[13] = e.cpu.mem.base + e.cpu.mem.size - 64;
    let mut out = Vec::new();
    let mut total = 0u64;
    while total < limit {
        e.cpu.left = 1_000_000;
        e.cpu.event = 0;
        e.run().unwrap();
        total += (1_000_000 - e.cpu.left) as u64;
        match (e.cpu.event, e.cpu.code) {
            (EV_NONE, _) => {}
            (EV_SVC, 1) => out.push(e.cpu.s.r[0] as u8),
            (EV_SVC, 0) => return (String::from_utf8_lossy(&out).into_owned(), total),
            (ev, c) => panic!("événement {ev} {c:x} pc {:x} lr {:x} : {}", e.cpu.s.r[15], e.cpu.s.r[14], String::from_utf8_lossy(&out)),
        }
    }
    panic!("pas de fin : pc {:x}", e.cpu.s.r[15]);
}

#[test]
fn elf() {
    let Ok(dir) = std::env::var("ARM7_ELF") else { return };
    let mut list: Vec<_> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "elf")).collect();
    list.sort();
    for p in list {
        let d = std::fs::read(&p).unwrap();
        let want = std::fs::read_to_string(p.with_extension("ref")).unwrap().replace('\r', "");
        for mode in ["interprété", "vérifié", "traduit"] {
            let (_ra, a, _rb, b) = engines(0x400_0000);
            let mut e = if mode == "interprété" { b } else { a };
            e.set_verify(mode == "vérifié");
            let t = std::time::Instant::now();
            let (out, n) = run_elf(&mut e, &d, 40_000_000_000);
            let s = t.elapsed().as_secs_f64();
            let _ = std::fs::write(p.with_extension(if mode == "traduit" { "out" } else { "outi" }), &out);
            let diffs: Vec<(usize, &str, &str)> = out.lines().zip(want.lines()).enumerate().filter(|(_, (x, y))| x.trim_end() != y.trim_end()).map(|(i, (x, y))| (i + 1, x, y)).collect();
            println!("{} {mode} : {} lignes, {} différentes, {n} instructions en {s:.2} s ({:.0} M/s), {} régions, {} blocs vérifiés, {} écarts", p.file_name().unwrap().to_string_lossy(), out.lines().count(), diffs.len(), n as f64 / s / 1e6, e.compiled, e.checked, e.mismatches);
            for (i, x, y) in diffs.iter().take(6) {
                println!("  ligne {i}\n    obtenu  {x}\n    attendu {y}");
            }
            for r in e.report.iter().take(5) {
                println!("  {r}");
            }
            assert!(diffs.is_empty() && out.lines().count() == want.lines().count() && e.mismatches == 0);
        }
    }
}
