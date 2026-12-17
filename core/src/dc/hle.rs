//! Démarrage sans le programme de la console : chargement du jeu, et appels système (lecteur, flash, police,
//! informations) rendus par du code de l'émulateur. Le disque est lu tel quel ; rien n'est déchiffré.
use super::disc::SECTOR;
use super::Dc;
use crate::sh4::cpu::{SR_BL, SR_MD, SR_RB};

/// Points d'entrée des appels système en RAM : une instruction illégale, reconnue par l'émulateur.
pub const STUBS: u32 = 0x8C00_1000;
pub const N_STUBS: u32 = 8;
/// Réponse à l'interruption (rte) posée par défaut.
const VECTORS: u32 = 0x8C00_0000;

#[derive(Default)]
pub struct Hle {
    pub on: bool,
    /// Requête en cours : (numéro, commande, paramètres, état).
    next: u32,
    last: u32,
    cmd: u32,
    params: [u32; 4],
    /// 1 en cours, 2 finie, -1 échec.
    status: i32,
    bytes: u32,
    /// Date de fin de la lecture en cours.
    ready: u64,
    sector_size: u32,
    pub log: bool,
    callback: u32,
    callback_arg: u32,
    mode: [u32; 4],
}

impl Hle {
    pub fn new() -> Hle {
        Hle { log: std::env::var_os("DC_HLELOG").is_some(), mode: [0, 0xB4, 0x19, 8], ..Default::default() }
    }
}

impl Dc {
    fn put_sectors(&mut self, fad: i32, n: u32, dst: u32) {
        for i in 0..n {
            let d = if self.hle.sector_size == 2352 {
                let mut s = [0u8; SECTOR];
                self.gd.disc.read(fad + i as i32, &mut s);
                s.to_vec()
            } else {
                self.gd.disc.data(fad + i as i32).to_vec()
            };
            let at = dst.wrapping_add(i * d.len() as u32);
            if at & 0x1C00_0000 == 0x0C00_0000 {
                self.ram_put(at, &d);
            } else {
                for (k, c) in d.chunks(4).enumerate() {
                    self.write((at & 0x1FFF_FFFF) + 4 * k as u32, u32::from_le_bytes(c.try_into().unwrap()), 4);
                }
            }
        }
        self.gd_bytes += n as u64 * 2048;
    }

    /// Fichier de la racine du disque : (FAD, octets).
    fn find_file(&mut self, name: &str) -> Option<(i32, u32)> {
        let base = self.gd.disc.boot_fad()?;
        let pvd = self.gd.disc.data(base + 16);
        if &pvd[1..6] != b"CD001" {
            return None;
        }
        let u32_at = |d: &[u8], i: usize| u32::from_le_bytes(d[i..i + 4].try_into().unwrap());
        let (mut lba, size) = (u32_at(&pvd, 156 + 2), u32_at(&pvd, 156 + 10));
        // Adresses du volume : absolues (secteurs depuis 00:02:00).
        for _ in 0..size.div_ceil(2048) {
            let d = self.gd.disc.data(lba as i32 + 150);
            let mut p = 0;
            while p + 33 < 2048 && d[p] != 0 {
                let n = d[p + 32] as usize;
                let id = String::from_utf8_lossy(&d[p + 33..(p + 33 + n).min(2048)]).to_string();
                let id = id.split(';').next().unwrap_or("").trim_end_matches('.').to_string();
                if id.eq_ignore_ascii_case(name.trim_end_matches('.')) {
                    return Some((u32_at(&d, p + 2) as i32 + 150, u32_at(&d, p + 10)));
                }
                p += d[p] as usize;
            }
            lba += 1;
        }
        None
    }

    /// État laissé par le programme de la console au lancement d'un jeu.
    pub fn hle_boot(&mut self) -> Result<(), String> {
        self.hle.on = true;
        self.hle.sector_size = 2048;
        self.hle.next = 2;
        self.hle_vectors();
        let head = self.gd.disc.header().ok_or("ce n'est pas un disque Dreamcast")?;
        let base = self.gd.disc.boot_fad().unwrap();
        self.put_sectors(base, 16, 0x8C00_8000);
        let name = String::from_utf8_lossy(&head[0x60..0x70]).trim().to_string();
        let (fad, size) = self.find_file(&name).ok_or_else(|| format!("{name} absent du disque"))?;
        if !self.gd.disc.gd {
            return Err("disque sans zone haute densité : programme brouillé, non géré sans le programme de la console".into());
        }
        self.put_sectors(fad, size.div_ceil(2048), 0x8C01_0000);
        self.hle_state(0x8C00_8300);
        Ok(())
    }
    /// Programme libre (ELF).
    pub fn hle_elf(&mut self, d: &[u8]) -> Result<(), String> {
        let bad = || "ELF illisible".to_string();
        if d.len() < 52 || &d[..4] != b"\x7FELF" || d[4] != 1 || d[5] != 1 || u16::from_le_bytes([d[18], d[19]]) != 42 {
            return Err("ce n'est pas un ELF pour SH-4".into());
        }
        self.hle.on = true;
        self.hle.sector_size = 2048;
        self.hle.next = 2;
        self.hle_vectors();
        let w = |i: usize| d.get(i..i + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).ok_or_else(bad);
        let h = |i: usize| d.get(i..i + 2).map(|b| u16::from_le_bytes(b.try_into().unwrap()) as usize).ok_or_else(bad);
        let (entry, ph, sz, n) = (w(24)?, w(28)? as usize, h(42)?, h(44)?);
        for i in 0..n {
            let p = ph + i * sz;
            if w(p)? != 1 {
                continue;
            }
            let (off, va, size, mem) = (w(p + 4)? as usize, w(p + 8)?, w(p + 16)? as usize, w(p + 20)? as usize);
            let mut data = d.get(off..off + size).ok_or_else(bad)?.to_vec();
            data.resize(mem.max(size).min(0x100_0000), 0);
            if va & 0x1C00_0000 == 0x0C00_0000 {
                self.ram_put(va, &data);
            }
        }
        self.hle_state(entry);
        Ok(())
    }
    /// Programme brut (1ST_READ.BIN en clair) chargé en 8C010000.
    pub fn hle_bin(&mut self, d: &[u8]) {
        self.hle.on = true;
        self.hle.sector_size = 2048;
        self.hle.next = 2;
        self.hle_vectors();
        self.ram_put(0x8C01_0000, d);
        self.hle_state(0x8C01_0000);
    }

    fn hle_state(&mut self, pc: u32) {
        let c = &mut self.e.cpu;
        c.set_sr(0x4000_00F0);
        c.set_fpscr(0x0004_0001);
        let s = &mut c.s;
        s.r = [0; 16];
        s.r[15] = 0x8C00_F400;
        s.gbr = 0x8C00_0000;
        s.vbr = 0x8C00_0000;
        s.pr = 0x8C01_0000;
        s.pc = pc;
        c.set_ccr(0x8000_0101 & 0x89AF);
        let _ = (SR_BL, SR_MD, SR_RB);
        // L'ARM boucle sur place jusqu'à ce qu'un pilote soit chargé.
        self.aica.ram_write(0, 4, 0xEAFF_FFFE);
        // Réglages vidéo et interruptions du programme de la console.
        let (load, vblank, ctl) = if self.cable == 0 { (0x020C_0359, 0x0208_0028, 0x100) } else { (0x020C_0359, 0x0103_0012, 0x150) };
        for (a, v) in [(0xD8u32, load), (0xDC, vblank), (0xD0, ctl), (0xCC, 0x0015_0208), (0xC8, 0x031D_0000), (0xE8, 0x0016_0000), (0xEC, 0xA4), (0x44, 0x0080_000D), (0x5C, 0x1413_BD3F), (0x50, 0), (0x54, 0x280)] {
            self.write(0x005F_8000 + a, v, 4);
        }
        for (a, v) in [(0x5F_6810u32, 0u32), (0x5F_6884, 0), (0x5F_6888, 0)] {
            self.write(a, v, 4);
        }
        self.on.pctra = 0xA;
    }

    fn hle_vectors(&mut self) {
        self.e.cpu.hooks = (STUBS, STUBS + 16 * N_STUBS);
        // Instruction inconnue (0xFFFD) puis rts ; nop : jamais atteints.
        for i in 0..N_STUBS {
            self.ram_put(STUBS + 16 * i, &[0xFD, 0xFF, 0x0B, 0x00, 0x09, 0x00]);
        }
        for (i, v) in [0xB0u32, 0xB4, 0xB8, 0xBC, 0xE0].into_iter().enumerate() {
            self.set_mem32(VECTORS + v, STUBS + 16 * i as u32);
        }
        // Vecteurs d'exception et d'interruption : rte ; nop.
        for v in [0x100u32, 0x400, 0x600] {
            self.ram_put(VECTORS + v, &[0x2B, 0x00, 0x09, 0x00]);
        }
        // Identité de la console (8 octets) et réglages d'usine (5 octets).
        let id: Vec<u8> = self.flash[0x1_A056..0x1_A05E].to_vec();
        self.ram_put(0x8C00_0068, &id);
        let f: Vec<u8> = self.flash[0x1_A000..0x1_A005].to_vec();
        self.ram_put(0x8C00_0070, &f);
    }

    /// Appel système n° `k` ; revient à l'appelant.
    pub fn hle_call(&mut self, k: u32) {
        let r: [u32; 16] = self.e.cpu.s.r;
        let (r4, r5, r6, r7) = (r[4], r[5], r[6], r[7]);
        if self.hle.log {
            println!("[bios] {k} r4={r4:08x} r5={r5:08x} r6={r6:08x} r7={r7:08x} pr={:08x}", self.e.cpu.s.pr);
        }
        let mut ret = 0u32;
        match k {
            // Informations.
            0 => {
                ret = match r7 {
                    3 => 0x8C00_0068,
                    2 => 0,
                    _ => 0,
                }
            }
            // Police : adresse dans la ROM (vide sans le programme de la console).
            1 => ret = if r[1] == 0 { 0xA010_0020 } else { 0 },
            2 => ret = self.hle_flash(r4, r5, r6, r7) as u32,
            3 => {
                if r6 == 0xFFFF_FFFF {
                    ret = 0;
                } else {
                    ret = self.hle_gd(r4, r5, r7);
                }
            }
            4 => {
                // 0 : préparation (rend la couleur du bord) ; 1 : retour au menu, le programme s'arrête.
                if r4 == 0 {
                    ret = 0x00C0_BEBC;
                } else {
                    self.halted = true;
                    self.break_slice();
                }
            }
            _ => {}
        }
        self.e.cpu.s.r[0] = ret;
        self.e.cpu.s.pc = self.e.cpu.s.pr;
    }

    fn hle_flash(&mut self, r4: u32, r5: u32, r6: u32, r7: u32) -> i32 {
        const PART: [(u32, u32); 5] = [(0x1_A000, 0x2000), (0x1_8000, 0x2000), (0x1_C000, 0x4000), (0x1_0000, 0x8000), (0, 0x1_0000)];
        match r7 {
            0 => match PART.get(r4 as usize) {
                Some(&(o, n)) => {
                    self.set_mem32(r5, o);
                    self.set_mem32(r5 + 4, n);
                    0
                }
                None => -1,
            },
            1 => {
                let (o, n) = (r4 as usize, r6 as usize);
                if o + n > 0x2_0000 {
                    return -1;
                }
                let d = self.flash[o..o + n].to_vec();
                self.ram_put(r5, &d);
                n as i32
            }
            2 => {
                let (o, n) = (r4 as usize, r6 as usize);
                if o + n > 0x2_0000 {
                    return -1;
                }
                let d = self.ram_slice(r5, n).to_vec();
                for (i, b) in d.into_iter().enumerate() {
                    self.flash[o + i] &= b;
                }
                self.flash_dirty = true;
                n as i32
            }
            3 => {
                for &(o, n) in &PART[1..] {
                    if o == r4 {
                        self.flash[o as usize..(o + n) as usize].fill(0xFF);
                        self.flash_dirty = true;
                        return 0;
                    }
                }
                -1
            }
            _ => -1,
        }
    }

    fn hle_gd(&mut self, r4: u32, r5: u32, r7: u32) -> u32 {
        match r7 {
            // Demande.
            0 => {
                if self.hle.status == 1 && self.hle.last != 0 {
                    return 0;
                }
                let id = self.hle.next;
                self.hle.next = self.hle.next.wrapping_add(1).max(2);
                self.hle.last = id;
                self.hle.cmd = r4;
                self.hle.bytes = 0;
                if r5 != 0 && !matches!(r4, 22 | 23 | 24 | 33) {
                    self.hle.params = std::array::from_fn(|i| self.mem32(r5.wrapping_add(4 * i as u32)));
                }
                self.hle.status = 1;
                self.hle.ready = self.now() + 20_000;
                if matches!(r4, 16 | 17 | 28 | 29 | 37 | 38) {
                    // Lecture : environ 4 Mo/s.
                    let n = self.hle.params[1] as u64 * 2048;
                    self.hle.ready = self.now() + 100_000 + n * 50;
                    if matches!(r4, 16 | 17 | 28 | 29) {
                        self.gd.disc.coming(self.hle.params[0] as i32, self.hle.params[1]);
                    }
                }
                id
            }
            // État d'une demande.
            1 => {
                if r4 == 0 || r4 != self.hle.last {
                    for i in 0..4 {
                        self.set_mem32(r5 + 4 * i, 0);
                    }
                    return 0;
                }
                let st = self.hle.status;
                let (a, n) = if st == -1 { (5, 0) } else { (0, self.hle.bytes) };
                self.set_mem32(r5, a);
                self.set_mem32(r5 + 4, 0);
                self.set_mem32(r5 + 8, n);
                self.set_mem32(r5 + 12, 0);
                if st != 1 {
                    self.hle.last = 0;
                    self.hle.status = 0;
                }
                st as u32
            }
            // Avance la demande.
            2 => {
                if self.hle.status == 1 && self.now() >= self.hle.ready {
                    self.hle_run();
                } else if self.hle.status == 1 {
                    // L'attente active avance plus vite.
                    let left = self.hle.ready - self.now();
                    self.e.cpu.left -= left.min(400) as i32;
                }
                0
            }
            3 => {
                self.hle.status = 0;
                self.hle.last = 0;
                0
            }
            // État du lecteur.
            4 => {
                let (s, t) = if self.gd.disc.tracks.is_empty() { (7, 0) } else { (if self.gd.playing { 3 } else { 1 }, if self.gd.disc.gd { 0x80 } else { 0x20 }) };
                self.set_mem32(r4, s);
                self.set_mem32(r4 + 4, t);
                0
            }
            5 => {
                self.hle.callback = r4;
                self.hle.callback_arg = r5;
                0
            }
            8 => {
                self.hle.status = 0;
                self.hle.last = 0;
                0
            }
            9 => {
                self.hle.status = 0;
                self.hle.last = 0;
                self.gd.playing = false;
                0
            }
            // Format des secteurs : [écrire/lire, 8192, 1024 (mode), taille].
            10 => {
                let p: [u32; 4] = std::array::from_fn(|i| self.mem32(r4 + 4 * i as u32));
                if p[0] == 0 {
                    self.hle.sector_size = if p[3] == 2352 { 2352 } else { 2048 };
                } else {
                    self.set_mem32(r4 + 4, 8192);
                    self.set_mem32(r4 + 8, if self.hle.sector_size == 2352 { 0 } else { 1024 });
                    let n = self.hle.sector_size;
                    self.set_mem32(r4 + 12, n);
                }
                0
            }
            _ => 0,
        }
    }

    fn hle_run(&mut self) {
        let p = self.hle.params;
        self.hle.status = 2;
        match self.hle.cmd {
            16 | 17 | 28 | 29 => {
                let (fad, n, dst) = (p[0] as i32, p[1], p[2]);
                self.gd.playing = false;
                self.put_sectors(fad, n, dst);
                self.hle.bytes = n * self.hle.sector_size;
            }
            18 | 19 => {
                let high = p[0] & 1 != 0;
                let d = self.gd.toc(high);
                // Même disposition, mots gros-boutistes retournés par le programme de la console.
                let w: Vec<u8> = d.chunks(4).flat_map(|c| [c[3], c[2], c[1], c[0]]).collect();
                self.ram_put(p[1], &w);
                self.hle.bytes = 408;
            }
            20 => {
                let n = self.gd.disc.tracks.len();
                let (a, b) = ((p[0] as usize).clamp(1, n) - 1, (p[1] as usize).clamp(1, n) - 1);
                let (s, e) = (self.gd.disc.tracks[a].fad, self.gd.disc.tracks[b].end);
                self.gd.play(s, e, p[2]);
            }
            21 => self.gd.play(p[0] as i32, p[1] as i32, p[2]),
            22 => self.gd.pause(true),
            23 => self.gd.pause(false),
            33 => self.gd.stop(),
            34 => {
                let d = self.gd.subcode(p[0] as u8 & 15);
                let n = (p[1] as usize).min(d.len());
                self.ram_put(p[2], &d[..n]);
                self.hle.bytes = n as u32;
            }
            35 => {
                let d = self.gd.session(p[0] as u8);
                self.ram_put(p[2], &d);
                self.hle.bytes = 6;
            }
            36 => {
                let (a, b) = self.gd.status_words();
                self.set_mem32(p[0], a);
                self.set_mem32(p[1], b);
            }
            40 => self.ram_put(p[0], b"GDC Version 1.10 1999-03-31\x02"),
            24 | 27 => {}
            // Réglages du lecteur : vitesse, veille, options et reprises de lecture.
            30 => {
                for (i, v) in self.hle.mode.into_iter().enumerate() {
                    self.set_mem32(p[0] + 4 * i as u32, v);
                }
                self.hle.bytes = 10;
            }
            31 => {
                self.hle.mode = p;
                self.hle.bytes = 10;
            }
            k => {
                if self.hle.log {
                    println!("[bios] commande du lecteur {k} inconnue");
                }
            }
        }
    }
}
