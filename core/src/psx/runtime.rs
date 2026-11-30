//! Processeur et sa mémoire, et les routines que le code traduit appelle par pointeur.
use super::r3000::*;
use super::recomp;

#[repr(C)]
pub struct Runner<M: Mem> {
    pub cpu: Cpu,
    pub mem: M,
}

impl<M: Mem> Runner<M> {
    pub fn install_helpers(&mut self) {
        let h = &mut self.cpu.helpers;
        h[recomp::H_LOAD] = h_load::<M> as *const () as usize;
        h[recomp::H_STORE] = h_store::<M> as *const () as usize;
        h[recomp::H_COP] = h_cop::<M> as *const () as usize;
        h[recomp::H_EXC] = h_exc::<M> as *const () as usize;
        h[recomp::H_GTE_WRITE] = h_gte_write::<M> as *const () as usize;
        h[recomp::H_GTE_READ] = h_gte_read::<M> as *const () as usize;
    }
    fn fault(&mut self, code: u32) {
        let ce = self.mem.fetch(self.cpu.pc).unwrap_or(0) >> 26 & 3;
        let (pc, slot, next) = (self.cpu.pc, self.cpu.in_slot, self.cpu.next_pc);
        self.cpu.exception(code, pc, slot, next, ce);
    }
}

const FAULT: u64 = 1 << 32;

// SAFETY (toutes) : `r` est l'état que le code traduit a reçu, seul à l'utiliser pendant l'appel.
unsafe extern "C" fn h_load<M: Mem>(r: *mut Runner<M>, a: u32, info: u32) -> u64 {
    let r = unsafe { &mut *r };
    let kind = info & 255;
    if a & [0, 0, 1, 1, 3][kind as usize] != 0 {
        r.cpu.cop0[BADV] = a;
        r.fault(EXC_ADEL);
        return FAULT;
    }
    match r.mem.load(&mut r.cpu, a, kind, info >> 8) {
        Some(v) => v as u64,
        None => {
            r.fault(EXC_DBE);
            FAULT
        }
    }
}

unsafe extern "C" fn h_store<M: Mem>(r: *mut Runner<M>, a: u32, v: u32, info: u32) -> u32 {
    let r = unsafe { &mut *r };
    let kind = info & 255;
    if a & [0, 1, 3, 0, 0][kind as usize] != 0 {
        r.cpu.cop0[BADV] = a;
        r.fault(EXC_ADES);
        return 1;
    }
    let cyc = info >> 8;
    let f = if kind >= 3 {
        let left = r.cpu.left;
        match r.mem.load(&mut r.cpu, a & !3, 4, cyc) {
            Some(w) => {
                r.cpu.left = left;
                r.mem.store(&mut r.cpu, a & !3, unaligned_store(kind == 3, a, v, w), 2, cyc)
            }
            None => 1,
        }
    } else {
        r.mem.store(&mut r.cpu, a, v, kind, cyc)
    };
    if f & 1 != 0 {
        // Écriture : le champ CE reste nul.
        let (pc, slot, next) = (r.cpu.pc, r.cpu.in_slot, r.cpu.next_pc);
        r.cpu.exception(EXC_DBE, pc, slot, next, 0);
        return 1;
    }
    if f & 2 != 0 && r.cpu.in_slot & 1 == 0 {
        r.cpu.pc = r.cpu.pc.wrapping_add(4);
        return 2;
    }
    0
}

unsafe extern "C" fn h_cop<M: Mem>(r: *mut Runner<M>, op: u32, v: u32, cyc: u32) -> u64 {
    let r = unsafe { &mut *r };
    match r.cpu.exec_cop(&mut r.mem, op, v, cyc) {
        Ok(x) => x.unwrap_or(0) as u64,
        Err((code, _)) => {
            r.fault(code);
            FAULT
        }
    }
}

unsafe extern "C" fn h_exc<M: Mem>(r: *mut Runner<M>, code: u32) {
    let r = unsafe { &mut *r };
    r.fault(code & 255);
}

unsafe extern "C" fn h_gte_write<M: Mem>(r: *mut Runner<M>, reg: u32, v: u32) {
    let r = unsafe { &mut *r };
    if reg < 32 {
        r.cpu.gte.write_data(reg as usize, v);
    } else {
        r.cpu.gte.write_ctrl(reg as usize - 32, v);
    }
}

unsafe extern "C" fn h_gte_read<M: Mem>(r: *mut Runner<M>, reg: u32) -> u32 {
    let r = unsafe { &mut *r };
    r.cpu.gte.read_data(reg as usize)
}
