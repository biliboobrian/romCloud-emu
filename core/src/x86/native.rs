//! Oracle indépendant (essais seulement, Windows x86-64) : les octets de l'instruction sont exécutés par le
//! processeur du PC lui-même, en mode 32 bits (segment de code 0x23 de Windows), donc y compris les formes
//! absentes du mode 64 bits (AAA, PUSHA, INC 40+r…). Registres, drapeaux, x87/MMX/SSE et mémoire sont
//! chargés avant et relus après.
use std::sync::{Mutex, MutexGuard};

extern "system" {
    fn VirtualAlloc(address: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
    fn AddVectoredExceptionHandler(first: u32, f: unsafe extern "system" fn(*mut ExcPtrs) -> i32) -> *mut u8;
}

#[repr(C)]
struct ExcPtrs {
    record: *mut u32,
    context: *mut u8,
}

pub const BASE: u32 = 0x1000_0000;
/// Code essayé, puis données (pile comprise).
pub const CODE: u32 = BASE + 0x1000;
pub const DATA: u32 = BASE + 0x10000;
pub const DATA_LEN: usize = 0x2000;
const ENTRY: u32 = BASE + 0x800;
const EXIT: u32 = BASE + 0x900;
const STATE: u32 = BASE + 0x2000;
const HOST_FX: u32 = STATE;
const IN_FX: u32 = STATE + 0x200;
const OUT_FX: u32 = STATE + 0x400;
const IN_R: u32 = STATE + 0x600;
/// Sommet de pile au chargement : une interruption y range un contexte, donc loin de l'état.
const IN_FL: u32 = BASE + 0xF000;
const OUT_R: u32 = STATE + 0x640;
const OUT_FL: u32 = STATE + 0x660;
const SAVE_RSP: u32 = STATE + 0x668;
pub const MARK: u32 = STATE + 0x680;
const STACK: u32 = BASE + 0x8000;

static LOCK: Mutex<bool> = Mutex::new(false);
static mut FAULT: u32 = 0;

unsafe extern "system" fn handler(p: *mut ExcPtrs) -> i32 {
    let ctx = (*p).context;
    let cs = *(ctx.add(0x38) as *const u16);
    if cs != 0x23 {
        return 0;
    }
    FAULT = *(*p).record;
    *(ctx.add(0x38) as *mut u16) = 0x33;
    *(ctx.add(0xF8) as *mut u64) = EXIT as u64;
    // EFLAGS : direction et alignement remis à zéro.
    *(ctx.add(0x44) as *mut u32) &= !0x4_0500;
    -1
}

pub struct Native(#[allow(dead_code)] MutexGuard<'static, bool>);

#[derive(Clone, PartialEq, Debug)]
pub struct State {
    pub r: [u32; 8],
    pub flags: u32,
    /// Image FXSAVE.
    pub fx: Vec<u8>,
}

pub fn open() -> Native {
    let mut g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !*g {
        // SAFETY : zone réservée aux essais.
        unsafe {
            let p = VirtualAlloc(BASE as *mut u8, 0x20000, 0x3000, 0x40);
            assert_eq!(p as usize, BASE as usize, "zone basse indisponible");
            AddVectoredExceptionHandler(1, handler);
            let mut e: Vec<u8> = Vec::new();
            e.extend([0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
            let abs = |e: &mut Vec<u8>, b: &[u8], a: u32| {
                e.extend(b);
                e.extend(a.to_le_bytes());
            };
            abs(&mut e, &[0x48, 0x0F, 0xAE, 0x04, 0x25], HOST_FX);
            abs(&mut e, &[0x48, 0x89, 0x24, 0x25], SAVE_RSP);
            abs(&mut e, &[0xB8], STACK);
            e.extend([0x48, 0x89, 0xC4, 0x6A, 0x23]);
            abs(&mut e, &[0x68], CODE);
            e.extend([0x48, 0xCB]);
            std::ptr::copy_nonoverlapping(e.as_ptr(), ENTRY as *mut u8, e.len());
            let mut e: Vec<u8> = Vec::new();
            abs(&mut e, &[0x48, 0x8B, 0x24, 0x25], SAVE_RSP);
            abs(&mut e, &[0x48, 0x0F, 0xAE, 0x0C, 0x25], HOST_FX);
            e.extend([0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5D, 0x5B, 0xFC, 0xC3]);
            std::ptr::copy_nonoverlapping(e.as_ptr(), EXIT as *mut u8, e.len());
        }
        *g = true;
    }
    Native(g)
}

impl Native {
    /// Adresse où l'instruction essayée commence (après le chargement des registres).
    pub fn insn_addr() -> u32 {
        CODE + PRE_LEN
    }
    pub fn mem(&mut self) -> &mut [u8] {
        // SAFETY : zone allouée par `open`.
        unsafe { std::slice::from_raw_parts_mut(DATA as *mut u8, DATA_LEN) }
    }
    /// Place les octets à exécuter ; ce qui suit relit l'état et revient en mode 64 bits.
    pub fn set_code(&mut self, code: &[u8]) {
        let mut e: Vec<u8> = Vec::new();
        let abs = |e: &mut Vec<u8>, b: &[u8], a: u32| {
            e.extend(b);
            e.extend(a.to_le_bytes());
        };
        abs(&mut e, &[0x0F, 0xAE, 0x0D], IN_FX);
        abs(&mut e, &[0xBC], IN_FL);
        e.push(0x9D);
        for r in 0..8u8 {
            abs(&mut e, &[0x8B, 5 | r << 3], IN_R + 4 * r as u32);
        }
        assert_eq!(e.len(), PRE_LEN as usize);
        e.extend(code);
        for r in 0..8u8 {
            abs(&mut e, &[0x89, 5 | r << 3], OUT_R + 4 * r as u32);
        }
        abs(&mut e, &[0xBC], STACK);
        e.push(0x9C);
        abs(&mut e, &[0x8F, 5], OUT_FL);
        e.extend([0x6A, 2, 0x9D]);
        abs(&mut e, &[0x0F, 0xAE, 5], OUT_FX);
        abs(&mut e, &[0xEA], EXIT);
        e.extend([0x33, 0]);
        // SAFETY : zone de code.
        unsafe { std::ptr::copy_nonoverlapping(e.as_ptr(), CODE as *mut u8, e.len()) };
    }
    /// Exécute le code placé ; Err : exception (code Windows).
    pub fn run(&mut self, s: &State) -> Result<State, u32> {
        // SAFETY : le code placé ne touche que la zone basse ; les exceptions reviennent par `handler`.
        unsafe {
            std::ptr::copy_nonoverlapping(s.fx.as_ptr(), IN_FX as *mut u8, 512);
            for k in 0..8 {
                *((IN_R + 4 * k) as *mut u32) = s.r[k as usize];
            }
            *(IN_FL as *mut u32) = s.flags;
            *(MARK as *mut u32) = 0;
            std::ptr::addr_of_mut!(FAULT).write(0);
            let f: extern "C" fn() = std::mem::transmute(ENTRY as usize);
            f();
            let fault = std::ptr::addr_of!(FAULT).read();
            if fault != 0 {
                return Err(fault);
            }
            let mut o = State { r: [0; 8], flags: *(OUT_FL as *const u32), fx: vec![0; 512] };
            for k in 0..8 {
                o.r[k as usize] = *((OUT_R + 4 * k) as *const u32);
            }
            std::ptr::copy_nonoverlapping(OUT_FX as *const u8, o.fx.as_mut_ptr(), 512);
            Ok(o)
        }
    }
    pub fn mark(&self) -> u32 {
        unsafe { *(MARK as *const u32) }
    }
}

const PRE_LEN: u32 = 7 + 5 + 1 + 48;
