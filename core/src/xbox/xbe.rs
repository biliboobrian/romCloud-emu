//! Exécutables de la Xbox (XBE) : en-tête, sections, données locales des fils, imports du noyau par numéro.
//! L'adresse d'entrée et celle des imports sont brouillées dans l'en-tête par un OU exclusif dont la
//! constante dépend du type d'exécutable (valeurs du format, publiées par nxdk) ; rien n'est chiffré.

#[derive(Clone, Debug, Default)]
pub struct Section {
    pub name: String,
    pub flags: u32,
    pub vaddr: u32,
    pub vsize: u32,
    pub raw: u32,
    pub raw_size: u32,
    /// Adresse de l'en-tête de la section dans l'image.
    pub header: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Xbe {
    pub data: Vec<u8>,
    pub base: u32,
    pub headers: u32,
    pub image: u32,
    pub entry: u32,
    pub thunks: u32,
    pub tls: u32,
    pub stack: u32,
    pub title: String,
    pub title_id: u32,
    pub sections: Vec<Section>,
    pub cert: u32,
    pub flags: u32,
}

impl Xbe {
    pub fn parse(data: Vec<u8>) -> Result<Xbe, String> {
        if data.len() < 0x178 || &data[..4] != b"XBEH" {
            return Err("pas un exécutable Xbox (XBE)".into());
        }
        let g = |o: usize| -> u32 { data.get(o..o + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap())) };
        let base = g(0x104);
        let off = |a: u32| a.wrapping_sub(base) as usize;
        let mut x = Xbe { base, headers: g(0x108), image: g(0x10C), tls: g(0x12C), stack: g(0x130), cert: g(0x118), flags: g(0x124), ..Default::default() };
        // Type d'exécutable : celui dont l'adresse d'entrée tombe dans l'image.
        let inside = |a: u32| a >= base && a < base.wrapping_add(x.image);
        let (e, t) = (g(0x128), g(0x158));
        let (retail, debug) = ((e ^ 0xA8FC_57AB, t ^ 0x5B6D_40B6), (e ^ 0x9485_9D4B, t ^ 0xEFB1_F152));
        (x.entry, x.thunks) = if inside(retail.0) && inside(retail.1) {
            retail
        } else if inside(debug.0) && inside(debug.1) {
            debug
        } else {
            return Err("adresse d'entrée hors de l'image".into());
        };
        let c = off(x.cert);
        x.title_id = g(c + 8);
        x.title = (0..40).map(|k| data.get(c + 12 + 2 * k..c + 14 + 2 * k).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]))).take_while(|&w| w != 0).filter_map(|w| char::from_u32(w as u32)).collect();
        let n = g(0x11C).min(512);
        let at = off(g(0x120));
        for k in 0..n as usize {
            let s = at + 0x38 * k;
            let name_at = off(g(s + 20));
            let name: String = data.get(name_at..).unwrap_or(&[]).iter().take_while(|&&b| b != 0).take(32).map(|&b| b as char).collect();
            x.sections.push(Section { name, flags: g(s), vaddr: g(s + 4), vsize: g(s + 8), raw: g(s + 12), raw_size: g(s + 16), header: g(0x120) + 0x38 * k as u32 });
        }
        x.data = data;
        Ok(x)
    }
}
