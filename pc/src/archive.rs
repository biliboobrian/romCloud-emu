//! Lecture d'un jeu : fichier simple, ou premier fichier d'une extension connue dans une archive .zip
//! (méthodes « stocké » et « deflate »).

/// (nom du fichier, contenu) du premier fichier de `zip` dont `wanted` accepte le nom.
pub fn zip_find(zip: &[u8], wanted: impl Fn(&str) -> bool) -> Result<(String, Vec<u8>), String> {
    let u16le = |o: usize| zip.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize);
    let u32le = |o: usize| zip.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    // Fin du répertoire central : cherchée depuis la fin (commentaire de 64 Kio au plus).
    let start = zip.len().saturating_sub(22 + 65_535);
    let eocd = (start..zip.len().saturating_sub(21))
        .rev()
        .find(|&o| zip[o..o + 4] == [0x50, 0x4B, 0x05, 0x06])
        .ok_or("archive .zip illisible")?;
    let count = u16le(eocd + 10).ok_or("archive tronquée")?;
    let mut p = u32le(eocd + 16).ok_or("archive tronquée")?;
    for _ in 0..count {
        if u32le(p) != Some(0x0201_4B50) {
            return Err("répertoire de l'archive illisible".into());
        }
        let method = u16le(p + 10).ok_or("archive tronquée")?;
        let csize = u32le(p + 20).ok_or("archive tronquée")?;
        let usize_ = u32le(p + 24).ok_or("archive tronquée")?;
        let (nlen, xlen, clen) = (u16le(p + 28).unwrap_or(0), u16le(p + 30).unwrap_or(0), u16le(p + 32).unwrap_or(0));
        let local = u32le(p + 42).ok_or("archive tronquée")?;
        let name = String::from_utf8_lossy(zip.get(p + 46..p + 46 + nlen).ok_or("archive tronquée")?).into_owned();
        p += 46 + nlen + xlen + clen;
        if name.ends_with('/') || !wanted(&name) {
            continue;
        }
        let lname = u16le(local + 26).ok_or("archive tronquée")?;
        let lextra = u16le(local + 28).ok_or("archive tronquée")?;
        let data_at = local + 30 + lname + lextra;
        let data = zip.get(data_at..data_at + csize).ok_or("archive tronquée")?;
        let out = match method {
            0 => data.to_vec(),
            8 => miniz_oxide::inflate::decompress_to_vec_with_limit(data, usize_.max(1) * 2 + 1024)
                .map_err(|e| format!("{name} : décompression impossible ({:?})", e.status))?,
            m => return Err(format!("{name} : méthode de compression {m} non gérée")),
        };
        let base = name.rsplit('/').next().unwrap_or(&name).to_string();
        return Ok((base, out));
    }
    Err("aucun jeu reconnu dans l'archive".into())
}

/// Extension en minuscules, sans le point.
pub fn extension(name: &str) -> String {
    std::path::Path::new(name).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

pub fn stem(name: &str) -> String {
    std::path::Path::new(name).file_stem().map(|e| e.to_string_lossy().into_owned()).unwrap_or_else(|| name.to_string())
}

/// Empreinte FNV-1a 64 bits (nom du dossier du jeu).
pub fn hash(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}
