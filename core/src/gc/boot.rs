//! Démarrage sans la ROM de la console : état laissé par celle-ci, chargeur du disque exécuté, ou programme DOL / ELF.
use super::hw::*;
use super::GameCube;
use crate::ppc::*;

/// Registres du processeur tels que la ROM les laisse.
pub fn init_regs(c: &mut Cpu) {
    c.s.msr = 0x2000 | 0x1000 | MSR_IR | MSR_DR | 2;
    c.sprs[SPR_HID0] = 0x0011_C464;
    c.sprs[SPR_HID2] = HID2_LSQE | HID2_WPE | HID2_PSE;
    c.sprs[SPR_WPAR] = 0x0C00_8000;
    for (i, (u, l)) in [(0x8000_1FFFu32, 0x0000_0002u32), (0, 0), (0, 0), (0xFFF0_001F, 0xFFF0_0001)].into_iter().enumerate() {
        c.sprs[SPR_IBAT0 + 2 * i] = u;
        c.sprs[SPR_IBAT0 + 2 * i + 1] = l;
    }
    for (i, (u, l)) in [(0x8000_1FFFu32, 0x0000_0002u32), (0xC000_1FFF, 0x0000_002A), (0, 0), (0xFFF0_001F, 0xFFF0_0001)].into_iter().enumerate() {
        c.sprs[SPR_DBAT0 + 2 * i] = u;
        c.sprs[SPR_DBAT0 + 2 * i + 1] = l;
    }
    c.s.fpscr = 0;
    c.rebuild(true);
}

const STUB: u32 = 0x8130_0000;

impl GameCube {
    fn low_memory(&mut self, pal: bool) {
        let r = &mut self.hw.ram;
        put32(r, 0x20, 0x0D15_EA5E);
        put32(r, 0x24, 1);
        put32(r, 0x28, RAM_SIZE);
        put32(r, 0x2C, 3);
        put32(r, 0x30, 0);
        put32(r, 0x34, 0x817F_E8C0);
        put32(r, 0xCC, pal as u32);
        put32(r, 0xD0, ARAM_SIZE);
        put32(r, 0xF0, RAM_SIZE);
        put32(r, 0xF8, 162_000_000);
        put32(r, 0xFC, 486_000_000);
        // Exceptions : retour immédiat tant que le système n'a pas installé les siennes.
        for v in 1..16 {
            put32(r, v * 0x100, 0x4C00_0064);
        }
    }

    /// Appelle une fonction du programme chargé ; rend r3.
    fn call(&mut self, pc: u32, args: &[u32]) -> Result<u32, String> {
        let c = &mut *self.engine.cpu;
        for (i, a) in args.iter().enumerate() {
            c.s.r[3 + i] = *a;
        }
        c.s.r[1] = 0x817F_E000;
        c.s.lr = STUB + 4;
        c.s.pc = pc;
        for _ in 0..4000 {
            let t = self.engine.cpu.now() + 100_000;
            self.engine.run(t)?;
            self.engine.cpu.stop = false;
            if self.engine.cpu.s.pc == STUB + 4 {
                return Ok(self.engine.cpu.s.r[3]);
            }
        }
        Err(format!("chargeur du disque bloqué en {:08x}", self.engine.cpu.s.pc))
    }

    pub fn boot_disc(&mut self) -> Result<(), String> {
        let read = |hw: &mut Hw, off: u64, n: usize| -> Result<Vec<u8>, String> {
            let mut b = vec![0; n];
            hw.disc.as_mut().unwrap().read(off, &mut b)?;
            Ok(b)
        };
        let head = read(&mut self.hw, 0, 0x440)?;
        let pal = be32(&read(&mut self.hw, 0x440, 0x20)?, 0x18) == 2;
        self.hw.ram[..0x20].copy_from_slice(&head[..0x20]);
        self.low_memory(pal);
        let app = read(&mut self.hw, 0x2440, 0x20)?;
        let (entry, size, trailer) = (be32(&app, 0x10), be32(&app, 0x14), be32(&app, 0x18));
        if size == 0 || size > 0x20_0000 {
            return Err("chargeur du disque absent".into());
        }
        let n = (size + trailer) as usize;
        let code = read(&mut self.hw, 0x2460, n)?;
        self.hw.ram[0x120_0000..0x120_0000 + n].copy_from_slice(&code);
        // Fonctions de passage : journal (retour immédiat) et adresse de retour (boucle).
        let s = (STUB & 0x01FF_FFFF) as usize;
        put32(&mut self.hw.ram, s, 0x4E80_0020);
        put32(&mut self.hw.ram, s + 4, 0x4800_0000);
        let args = s + 0x100;
        let a = |i: usize| STUB + 0x100 + 4 * i as u32;
        self.call(entry, &[a(0), a(1), a(2)])?;
        let f = |hw: &Hw, i: usize| be32(&hw.ram, args + 4 * i);
        let (init, main, close) = (f(&self.hw, 0), f(&self.hw, 1), f(&self.hw, 2));
        self.call(init, &[STUB])?;
        for _ in 0..1000 {
            if self.call(main, &[a(0), a(1), a(2)])? == 0 {
                break;
            }
            let (dst, len, off) = (f(&self.hw, 0) as usize & 0x01FF_FFFF, f(&self.hw, 1) as usize, f(&self.hw, 2));
            let d = read(&mut self.hw, off as u64, len)?;
            if dst + len > RAM_SIZE as usize {
                return Err("chargeur du disque : adresse hors de la mémoire".into());
            }
            self.hw.ram[dst..dst + len].copy_from_slice(&d);
            self.engine.cpu.code.clear();
        }
        let start = self.call(close, &[])?;
        // BI2 sous la table des fichiers, si le chargeur ne l'a pas placé.
        let fst = be32(&self.hw.ram, 0x38);
        if be32(&self.hw.ram, 0xF4) == 0 && fst > 0x8000_2000 {
            let at = ((fst & 0x01FF_FFFF) as usize - 0x2000) & !31;
            let b = read(&mut self.hw, 0x440, 0x2000)?;
            if at > 0x10_0000 {
                self.hw.ram[at..at + 0x2000].copy_from_slice(&b);
                put32(&mut self.hw.ram, 0xF4, 0x8000_0000 | at as u32);
                put32(&mut self.hw.ram, 0x34, 0x8000_0000 | at as u32);
            }
        }
        self.start(start);
        Ok(())
    }

    fn start(&mut self, pc: u32) {
        let c = &mut *self.engine.cpu;
        c.s.r = [0; 32];
        c.s.r[1] = 0x816F_FFF0;
        c.s.pc = pc;
        c.code.clear();
    }

    /// Programme seul : DOL ou ELF.
    pub fn boot_file(&mut self, d: &[u8]) -> Result<(), String> {
        self.low_memory(false);
        let ram = &mut self.hw.ram;
        let mut put = |addr: u32, b: &[u8]| -> Result<(), String> {
            let a = (addr & 0x01FF_FFFF) as usize;
            ram.get_mut(a..a + b.len()).ok_or("programme hors de la mémoire")?.copy_from_slice(b);
            Ok(())
        };
        let get = |o: usize, n: usize| d.get(o..o + n).ok_or("programme tronqué");
        let entry;
        if d.starts_with(&[0x7F, b'E', b'L', b'F']) {
            if d.len() < 0x34 || d[4] != 1 || d[5] != 2 {
                return Err("ELF : 32 bits gros-boutiste attendu".into());
            }
            entry = be32(d, 0x18);
            let (po, es, n) = (be32(d, 0x1C) as usize, be16(d, 0x2A) as usize, be16(d, 0x2C) as usize);
            for i in 0..n {
                let h = get(po + i * es, 0x20)?;
                if be32(h, 0) == 1 {
                    let (o, va, fs) = (be32(h, 4) as usize, be32(h, 8), be32(h, 0x10) as usize);
                    put(va, get(o, fs)?)?;
                }
            }
        } else {
            let h = get(0, 0x100)?;
            for i in 0..18 {
                let (o, a, n) = (be32(h, 4 * i) as usize, be32(h, 0x48 + 4 * i), be32(h, 0x90 + 4 * i) as usize);
                if n != 0 {
                    put(a, get(o, n)?)?;
                }
            }
            entry = be32(h, 0xE0);
        }
        if entry & 0xFC00_0000 != 0x8000_0000 {
            return Err(format!("point d'entrée {entry:08x} inattendu"));
        }
        self.start(entry);
        Ok(())
    }
}
