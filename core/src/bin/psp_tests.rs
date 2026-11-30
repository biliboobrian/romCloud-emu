//! Suite pspautotests : exécute des .prx et compare leur sortie à celle relevée sur la console (.expected).
//!
//!   psp_tests <dossier tests> <dossier de travail> [filtre ...] [-v] [-q] [--interp] [--verify] [--fast]
//!
//! -v : première différence ; -q : total par catégorie seulement ; --fast : arithmétique du jeu (pas exacte).
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use romcloud_emu::psp::{vfpu, Psp};

fn find(d: &Path, out: &mut Vec<PathBuf>) {
    let Ok(r) = std::fs::read_dir(d) else { return };
    for e in r.flatten() {
        let p = e.path();
        if p.is_dir() {
            find(&p, out);
        } else if p.extension().is_some_and(|x| x == "prx") && p.with_extension("expected").exists() {
            out.push(p);
        }
    }
}

fn norm(s: &[u8]) -> Vec<String> {
    let s = String::from_utf8_lossy(s).replace("\r\n", "\n");
    s.trim_end().lines().map(|l| l.trim_end().to_string()).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    let root = PathBuf::from(pos[0]);
    let work = PathBuf::from(pos[1]);
    let filters: Vec<String> = pos[2..].iter().map(|s| s.to_string()).collect();
    let mut tests = Vec::new();
    find(&root, &mut tests);
    tests.sort();
    tests.retain(|t| {
        let n = t.to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/");
        filters.is_empty() || filters.iter().any(|f| n.contains(f.as_str()))
    });
    vfpu::EXACT.store(!flag("--fast"), Ordering::Relaxed);
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(String, bool, String)>> = Mutex::new(Vec::new());
    let jobs = std::env::var("JOBS").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize);
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(t) = tests.get(i) else { return };
                let name = t.strip_prefix(&root).unwrap().with_extension("").to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/");
                let dir = work.join(name.replace('/', "_"));
                let _ = std::fs::remove_dir_all(dir.join("ms0"));
                let _ = std::fs::create_dir_all(dir.join("ms0"));
                let r = std::panic::catch_unwind(|| run(t, &dir, flag("--interp"), flag("--verify"), !flag("--fast")));
                let (out, note) = r.unwrap_or_else(|_| (Vec::new(), "panique".into()));
                let _ = std::fs::write(dir.join("out.txt"), &out);
                let exp = norm(&std::fs::read(t.with_extension("expected")).unwrap_or_default());
                let got = norm(&out);
                let ok = exp == got;
                let mut msg = note;
                if !ok {
                    let k = exp.iter().zip(&got).position(|(a, b)| a != b).unwrap_or(exp.len().min(got.len()));
                    let same = exp.iter().zip(&got).filter(|(a, b)| a == b).count();
                    let e: &str = exp.get(k).map(|s| s.as_str()).unwrap_or("<fin>");
                    let g: &str = got.get(k).map(|s| s.as_str()).unwrap_or("<fin>");
                    msg = format!("{same}/{} lignes ; ligne {} : attendu « {} », obtenu « {} » {msg}", exp.len(), k + 1, cut(e), cut(g));
                }
                results.lock().unwrap().push((name, ok, msg));
            });
        }
    });
    let mut r = results.into_inner().unwrap();
    r.sort();
    let mut cats: std::collections::BTreeMap<String, (u32, u32)> = Default::default();
    for (n, ok, m) in &r {
        let c = n.split('/').next().unwrap().to_string();
        let e = cats.entry(c).or_default();
        e.1 += 1;
        e.0 += *ok as u32;
        if !flag("-q") {
            println!("{} {n}{}", if *ok { "ok  " } else { "FAUX" }, if flag("-v") { format!(" : {m}") } else { String::new() });
        }
    }
    let (mut a, mut b) = (0, 0);
    for (c, (x, y)) in cats {
        println!("{c:10} {x}/{y}");
        a += x;
        b += y;
    }
    println!("total {a}/{b}");
}

fn cut(s: &str) -> String {
    s.chars().take(110).collect()
}

fn run(t: &Path, dir: &Path, interp: bool, verify: bool, exact: bool) -> (Vec<u8>, String) {
    let mut p = match Psp::empty(Some(dir)) {
        Ok(p) => p,
        Err(e) => return (Vec::new(), e),
    };
    p.log_unknown = std::env::var("LOG").is_ok();
    p.e.interp = interp;
    p.e.exact = exact;
    if verify {
        p.e.set_verify(true);
    }
    if let Err(e) = p.boot(t) {
        return (Vec::new(), e);
    }
    let start = Instant::now();
    while !p.stop && p.fatal.is_none() && p.vblanks < 60 * 60 && start.elapsed().as_secs() < 20 {
        p.run_to_vblank();
    }
    let mut note = String::new();
    if let Some(f) = &p.fatal {
        note = format!("[{f}]");
    } else if !p.stop {
        note = "[délai]".into();
    }
    if verify {
        note += &format!(" [{} blocs, {} différents {:?}]", p.e.checked, p.e.mismatches, p.e.report.first());
    }
    (std::mem::take(&mut p.output), note)
}
