//! Cartouches de la GX4000 : fichier .cpr (conteneur RIFF « AMS! », blocs « cb00 » à « cb31 » d'une page de
//! 16 Ko au plus) ou image brute des pages à la suite.

pub const PAGE: usize = 0x4000;

/// Pages de la cartouche à la suite ; leur nombre est une puissance de deux (les pages absentes sont vides,
/// les numéros au-delà repassent sur les premières).
pub fn load(file: &[u8]) -> Result<Vec<u8>, String> {
    let mut pages: Vec<u8> = Vec::new();
    if file.len() >= 12 && &file[..4] == b"RIFF" && &file[8..12] == b"AMS!" {
        let mut at = 12;
        while at + 8 <= file.len() {
            let id = &file[at..at + 4];
            let len = u32::from_le_bytes(file[at + 4..at + 8].try_into().unwrap()) as usize;
            let data = &file[at + 8..(at + 8 + len).min(file.len())];
            let number = |d: u8| d.is_ascii_digit().then(|| (d - b'0') as usize);
            if let (b"cb", Some(tens), Some(units)) = (&id[..2], number(id[2]), number(id[3])) {
                let n = tens * 10 + units;
                if n < 32 {
                    if pages.len() < (n + 1) * PAGE {
                        pages.resize((n + 1) * PAGE, 0);
                    }
                    let len = data.len().min(PAGE);
                    pages[n * PAGE..n * PAGE + len].copy_from_slice(&data[..len]);
                }
            }
            // Les blocs sont alignés sur deux octets.
            at += 8 + len + (len & 1);
        }
        if pages.is_empty() {
            return Err("cartouche .cpr sans page".into());
        }
    } else {
        if file.len() < 0x100 || file.len() > 32 * PAGE {
            return Err("image de cartouche GX4000 : taille inattendue".into());
        }
        pages = file.to_vec();
    }
    let count = pages.len().div_ceil(PAGE).next_power_of_two();
    pages.resize(count * PAGE, 0);
    Ok(pages)
}
