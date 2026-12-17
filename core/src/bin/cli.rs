//! Essais sur PC : un jeu exécuté sans fenêtre.
//!
//!   emu-cli <jeu> [--system gb] [--frames 600] [--interp] [--verify] [--cache dossier] [--precompile]
//!           [--input image:boutons,…] [--png image.png] [--png-every N dossier]
//!
//! --interp : interpréteur seul ; --verify : chaque bloc recompilé refait par l'interpréteur et comparé ;
//! --input 300:8,310:0 : boutons enfoncés à partir de l'image 300 (masque du système ; Game Boy : A 1,
//! B 2, Select 4, Start 8, droite 16, gauche 32, haut 64, bas 128).
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use romcloud_emu::gb::Gb;
use romcloud_emu::system::Machine;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage : emu-cli <jeu> [--frames N] [--interp] [--verify] [--cache dossier] [--precompile] [--input i:b,…] [--png f.png]");
        std::process::exit(2);
    }
    let rom_path = &args[1];
    let mut frames = 600u32;
    let mut interp = false;
    let mut verify = false;
    let mut cache: Option<PathBuf> = None;
    let mut precompile = false;
    let mut inputs: Vec<(u32, u32)> = Vec::new();
    let mut png: Option<String> = None;
    let mut png_every: Option<(u32, PathBuf)> = None;
    let mut system = String::from("gb");
    let mut wav: Option<String> = None;
    let mut filter = romcloud_emu::filter::Filter::None;
    let mut scale: u32 = 1;
    let mut view = false;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => {
                frames = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--interp" => interp = true,
            // Affichage sur le processeur graphique (comme les applications) : images jamais relues.
            "--view" => view = true,
            "--verify" => verify = true,
            "--precompile" => precompile = true,
            "--cache" => {
                cache = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--input" => {
                for part in args[i + 1].split(',') {
                    let (f, b) = part.split_once(':').unwrap();
                    inputs.push((f.parse().unwrap(), b.parse().unwrap()));
                }
                i += 1;
            }
            "--png" => {
                png = Some(args[i + 1].clone());
                i += 1;
            }
            "--png-every" => {
                png_every = Some((args[i + 1].parse().unwrap(), PathBuf::from(&args[i + 2])));
                i += 2;
            }
            "--scale" => {
                scale = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--filter" => {
                filter = romcloud_emu::filter::Filter::from_index(args[i + 1].parse().unwrap());
                i += 1;
            }
            "--wav" => {
                wav = Some(args[i + 1].clone());
                i += 1;
            }
            "--system" => {
                system = args[i + 1].clone();
                i += 1;
            }
            other => panic!("option inconnue : {other}"),
        }
        i += 1;
    }
    inputs.sort();
    if system != "gb" && system != "gbc" {
        run_generic(&system, rom_path, frames, &inputs, png, png_every, cache.as_deref(), wav, filter, verify, precompile, scale, view);
        return;
    }
    let rom = std::fs::read(rom_path).expect("lecture du jeu");
    if let Some(dir) = &cache {
        std::fs::create_dir_all(dir).unwrap();
    }
    let mut gb = Gb::new(rom, cache.as_deref(), !interp).expect("jeu");
    gb.verify = verify;
    println!("{} ({})", gb.title(), if gb.bus.cgb { "Game Boy Color" } else { "Game Boy" });
    if precompile {
        let t = Instant::now();
        let n = gb.precompile();
        println!("traduction à l'import : {n} blocs en {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
    }
    let mut buttons = 0u32;
    let mut next_input = 0;
    let mut audio = Vec::new();
    let t = Instant::now();
    for f in 0..frames {
        while next_input < inputs.len() && inputs[next_input].0 <= f {
            buttons = inputs[next_input].1;
            next_input += 1;
        }
        gb.run_frame(buttons);
        gb.take_audio(&mut audio);
        if let Some((every, dir)) = &png_every {
            if f % every == 0 {
                std::fs::create_dir_all(dir).unwrap();
                write_png(&dir.join(format!("{f:05}.png")), gb.frame(), 160, 144);
            }
        }
    }
    let secs = t.elapsed().as_secs_f64();
    println!("{frames} images en {:.2} s ({:.0} images/s, {:.1} × la vitesse réelle)", secs, frames as f64 / secs, frames as f64 / secs / 59.73);
    println!("{}", gb.stats());
    {
        use romcloud_emu::system::Machine;
        let info = gb.info();
        let want = frames as f64 / info.fps * info.sample_rate as f64;
        println!("son : {} échantillons stéréo ({:+.2} % par rapport aux {frames} images à {:.3} images/s, {} Hz)", audio.len() / 2, (audio.len() as f64 / 2.0 / want - 1.0) * 100.0, info.fps, info.sample_rate);
        if let Some(p) = wav {
            write_wav(&p, info.sample_rate, &audio);
        }
    }
    if verify {
        println!("vérification : {} blocs différents de l'interpréteur", gb.mismatches);
        for line in gb.verify_report() {
            println!("  {line}");
        }
    }
    if !gb.bus.serial_out.is_empty() {
        println!("port série : {}", String::from_utf8_lossy(&gb.bus.serial_out));
    }
    if let Some(p) = png {
        write_png(std::path::Path::new(&p), gb.frame(), 160, 144);
        println!("image : {p}");
    }
    gb.flush();
}

/// Son en fichier WAV (16 bits, stéréo).
fn write_wav(p: &str, rate: u32, audio: &[i16]) {
    let mut out = Vec::new();
    let data = audio.len() as u32 * 2;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for s in audio {
        out.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(p, out).expect("écriture du son");
    println!("son : {p}");
}

/// Autres systèmes : par l'interface commune des machines.
fn run_generic(system: &str, path: &str, frames: u32, inputs: &[(u32, u32)], png: Option<String>, png_every: Option<(u32, PathBuf)>, dir: Option<&std::path::Path>, wav: Option<String>, filter: romcloud_emu::filter::Filter, verify: bool, precompile: bool, scale: u32, view: bool) {
    if let Some(d) = dir {
        std::fs::create_dir_all(d).unwrap();
    }
    let mut m = romcloud_emu::system::open_path(system, path.as_ref(), dir, true).expect("jeu");
    m.set_verify(verify);
    m.set_layer_capture(matches!(filter, romcloud_emu::filter::Filter::XbrzLayers(_)));
    m.set_internal_scale(scale);
    let gv = if view { m.gpu_view() } else { None };
    // Image courante : relue de l'affichage sur le processeur graphique s'il y en a un.
    let shot = |m: &dyn romcloud_emu::system::Machine, slot: usize| -> (Vec<u32>, usize, usize) {
        match gv.as_ref().and_then(|v| v.read(slot)) {
            Some((px, w, h)) => (px, w as usize, h as usize),
            None => {
                let i = m.info();
                (m.frame().to_vec(), i.width as usize, i.height as usize)
            }
        }
    };
    if precompile {
        let t = Instant::now();
        let n = m.precompile();
        println!("traduction à l'import : {n} blocs en {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
    }
    let info = m.info();
    let mut buttons = 0;
    let mut next = 0;
    let mut audio = Vec::new();
    let gpu0 = romcloud_emu::vk_driver::gpu_time().unwrap_or_default();
    let t = Instant::now();
    let mut slow: Vec<(u32, f64)> = Vec::new();
    let pace = std::env::var_os("EMU_PACE").is_some();
    let mut cadence = std::env::var_os("EMU_CADENCE").map(|_| (0u64, Vec::new()));
    let mut each = std::env::var_os("EMU_FILTER_EACH").map(|_| (Vec::new(), 0.0f64, 0xCBF2_9CE4_8422_2325u64));
    for f in 0..frames {
        while next < inputs.len() && inputs[next].0 <= f {
            buttons = inputs[next].1;
            next += 1;
        }
        // EMU_PACE : vitesse de la console (à-coups mesurés avec autant de temps de fond que dans l'application).
        if pace {
            let at = std::time::Duration::from_secs_f64(f as f64 / info.fps);
            std::thread::sleep(at.saturating_sub(t.elapsed()));
        }
        let tf = Instant::now();
        m.run_frame(buttons);
        if let Some(v) = &gv {
            v.capture(f as usize % romcloud_emu::gpu_view::SLOTS);
        }
        // EMU_FILTER_EACH : rendu par plans à chaque image, comme les applications (durée et empreinte).
        if let (Some(e), romcloud_emu::filter::Filter::XbrzLayers(n)) = (each.as_mut(), filter) {
            let t = Instant::now();
            m.render_layers(n as usize, &mut e.0);
            e.1 += t.elapsed().as_secs_f64();
            e.2 = e.0.iter().step_by(7).fold(e.2, |h, &p| (h ^ p as u64).wrapping_mul(0x100_0000_01B3));
        }
        let dt = tf.elapsed().as_secs_f64() * 1000.0;
        if dt > 1000.0 / info.fps {
            slow.push((f, dt));
        }
        // EMU_CADENCE : images qui diffèrent de la précédente.
        if let Some((last, seen)) = cadence.as_mut() {
            let (px, ..) = shot(&*m, f as usize % romcloud_emu::gpu_view::SLOTS);
            let h = px.iter().fold(0u64, |h, &p| (h ^ p as u64).wrapping_mul(0x100_0000_01B3).rotate_left(9));
            seen.push(h != *last);
            *last = h;
        }
        m.take_audio(&mut audio);
        if let Some((every, d)) = &png_every {
            if f % every == 0 {
                std::fs::create_dir_all(d).unwrap();
                let (px, w, h) = shot(&*m, f as usize % romcloud_emu::gpu_view::SLOTS);
                write_png(&d.join(format!("{f:05}.png")), &px, w, h);
            }
        }
    }
    let secs = t.elapsed().as_secs_f64();
    if let Some((_, seen)) = &cadence {
        for (k, c) in seen.chunks(100).enumerate() {
            println!("cadence {:5} : {:3} % {}", 100 * k, c.iter().filter(|x| **x).count() * 100 / c.len(), c.iter().map(|&x| if x { 'X' } else { '.' }).collect::<String>());
        }
    }
    println!("{frames} images en {secs:.2} s ({:.0} images/s, {:.1} × la vitesse réelle)", frames as f64 / secs, frames as f64 / secs / info.fps);
    if let Some((s, n)) = romcloud_emu::vk_driver::gpu_time() {
        let per = frames.max(1) as f64;
        println!("processeur graphique : {:.3} ms et {:.1} envois par image (image : {:.3} ms)", (s - gpu0.0) * 1000.0 / per, (n - gpu0.1) as f64 / per, secs * 1000.0 / per);
    }
    if let Some(e) = &each {
        println!("rendu par plans à chaque image : {:.2} ms par image, empreinte {:016x}", e.1 * 1000.0 / frames.max(1) as f64, e.2);
    }
    if !slow.is_empty() {
        let worst = slow.iter().cloned().fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
        let list: Vec<String> = slow.iter().take(40).map(|(f, d)| format!("{f}:{d:.0}")).collect();
        println!("images trop lentes : {} (pire {:.1} ms à l'image {}) {}", slow.len(), worst.1, worst.0, list.join(" "));
    }
    println!("{}", m.stats());
    if verify {
        for line in m.verify_report() {
            println!("  {line}");
        }
    }
    let peak = audio.iter().map(|s| (*s as i32).abs()).max().unwrap_or(0);
    let rms = (audio.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / audio.len().max(1) as f64).sqrt();
    let info = m.info();
    let want = frames as f64 / info.fps * info.sample_rate as f64;
    println!("son : {} échantillons stéréo ({:+.2} % par rapport aux {frames} images à {:.3} images/s, {} Hz), crête {peak}, efficace {rms:.0}", audio.len() / 2, (audio.len() as f64 / 2.0 / want - 1.0) * 100.0, info.fps, info.sample_rate);
    if let Some(p) = wav {
        write_wav(&p, info.sample_rate, &audio);
    }
    if let Some(p) = png {
        let (mut out, mut tmp) = (Vec::new(), Vec::new());
        let t = Instant::now();
        let (px, iw, ih) = shot(&*m, (frames as usize + romcloud_emu::gpu_view::SLOTS - 1) % romcloud_emu::gpu_view::SLOTS);
        // Rendu par plans : premier appel (préparation), puis durée d'un appel courant.
        let layered = match filter {
            romcloud_emu::filter::Filter::XbrzLayers(n) => {
                let mut r = m.render_layers(n as usize, &mut out);
                let ms = steady(&mut || r = m.render_layers(n as usize, &mut out));
                println!("rendu par plans (appel courant) : {:.2} ms (médiane), {:.2} ms (minimum)", ms.0, ms.1);
                r
            }
            _ => None,
        };
        let (fw, fh) = match layered {
            Some(size) => size,
            None => {
                // Premier appel (préparation, fils), puis durée d'un appel courant.
                let mut r = romcloud_emu::filter::apply(filter, &px, iw, ih, &mut out, &mut tmp);
                let ms = steady(&mut || r = romcloud_emu::filter::apply(filter, &px, iw, ih, &mut out, &mut tmp));
                println!("filtre (appel courant) : {:.2} ms (médiane), {:.2} ms (minimum)", ms.0, ms.1);
                r
            }
        };
        println!("filtre {filter:?} : {fw} × {fh} en {:.2} ms", t.elapsed().as_secs_f64() * 1000.0);
        write_png(std::path::Path::new(&p), &out, fw, fh);
        println!("image : {p}");
    }
    m.flush();
}

/// Durée d'un appel au rythme d'un jeu (un appel toutes les 8 ms, comme entre deux images) : médiane et
/// minimum sur 30 appels, en millisecondes.
fn steady(f: &mut dyn FnMut()) -> (f64, f64) {
    let mut ms: Vec<f64> = (0..30)
        .map(|_| {
            // Attente active : le fil reste sur son cœur, comme pendant l'émulation d'une image.
            let wait = Instant::now();
            while wait.elapsed().as_millis() < 8 {
                std::hint::spin_loop();
            }
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    ms.sort_by(|a, b| a.total_cmp(b));
    (ms[ms.len() / 2], ms[0])
}

/// PNG sans compression (blocs « stored » de zlib) : suffisant pour regarder une image.
fn write_png(path: &std::path::Path, px: &[u32], w: usize, h: usize) {
    let mut raw = Vec::with_capacity(h * (w * 4 + 1));
    for y in 0..h {
        raw.push(0);
        for x in 0..w {
            raw.extend_from_slice(&px[y * w + x].to_le_bytes());
        }
    }
    let mut z = vec![0x78, 0x01];
    for (k, chunk) in raw.chunks(65535).enumerate() {
        let last = (k + 1) * 65535 >= raw.len();
        z.push(last as u8);
        z.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(chunk.len() as u16)).to_le_bytes());
        z.extend_from_slice(chunk);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    for (kind, data) in [(b"IHDR", ihdr), (b"IDAT", z), (b"IEND", Vec::new())] {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut c = kind.to_vec();
        c.extend_from_slice(&data);
        out.extend_from_slice(&c);
        out.extend_from_slice(&crc32(&c).to_be_bytes());
    }
    std::fs::File::create(path).and_then(|mut f| f.write_all(&out)).expect("écriture de l'image");
}

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}
