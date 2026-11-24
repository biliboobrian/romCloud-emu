//! Mémoire où le code traduit s'exécute.
//! - Android / Linux : un fichier du dossier du jeu projeté deux fois, en écriture et en exécution (jamais
//!   les deux à la fois sur les mêmes pages, comme le permet Android aux applications) ; sans dossier,
//!   mémoire anonyme.
//! - Windows (essais sur PC) : VirtualAlloc en lecture, écriture et exécution.
use std::path::Path;

const CHUNK: usize = 8 << 20;

struct Chunk {
    write: *mut u8,
    exec: *const u8,
    used: usize,
}

pub struct ExecMemory {
    chunks: Vec<Chunk>,
    #[cfg_attr(windows, allow(dead_code))]
    dir: Option<std::path::PathBuf>,
}

// SAFETY : la mémoire n'est utilisée que par le thread de la machine qui la possède.
unsafe impl Send for ExecMemory {}

impl ExecMemory {
    pub fn new(dir: Option<&Path>) -> Result<ExecMemory, String> {
        Ok(ExecMemory { chunks: Vec::new(), dir: dir.map(Path::to_path_buf) })
    }

    /// Copie `code` dans la mémoire exécutable ; rend son adresse d'exécution.
    pub fn place(&mut self, code: &[u8]) -> Result<*const u8, String> {
        let need = (code.len() + 15) & !15;
        if need > CHUNK {
            return Err("bloc trop grand".into());
        }
        if self.chunks.last().is_none_or(|c| c.used + need > CHUNK) {
            let chunk = self.new_chunk()?;
            self.chunks.push(chunk);
        }
        let c = self.chunks.last_mut().unwrap();
        // SAFETY : `used + need` reste dans le morceau, projeté en écriture sur CHUNK octets.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), c.write.add(c.used), code.len());
            let exec = c.exec.add(c.used);
            flush(c.write.add(c.used), exec, code.len());
            c.used += need;
            Ok(exec)
        }
    }

    #[cfg(windows)]
    fn new_chunk(&mut self) -> Result<Chunk, String> {
        extern "system" {
            fn VirtualAlloc(address: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
        }
        // MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE
        let p = unsafe { VirtualAlloc(std::ptr::null_mut(), CHUNK, 0x3000, 0x40) };
        if p.is_null() {
            return Err("VirtualAlloc impossible".into());
        }
        Ok(Chunk { write: p, exec: p, used: 0 })
    }

    #[cfg(unix)]
    fn new_chunk(&mut self) -> Result<Chunk, String> {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        }
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const PROT_EXEC: i32 = 4;
        const MAP_SHARED: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        const MAP_ANONYMOUS: i32 = 0x20;
        let failed = |p: *mut u8| p.is_null() || p as isize == -1;
        match &self.dir {
            Some(dir) => {
                let path = dir.join(format!("exec-{}.mem", self.chunks.len()));
                let file = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .open(&path)
                    .map_err(|e| format!("{} : {e}", path.display()))?;
                file.set_len(CHUNK as u64).map_err(|e| e.to_string())?;
                let fd = file.as_raw_fd();
                let w = unsafe { mmap(std::ptr::null_mut(), CHUNK, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) };
                let x = unsafe { mmap(std::ptr::null_mut(), CHUNK, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0) };
                // Les projections restent après la fermeture et la suppression du fichier.
                let _ = std::fs::remove_file(&path);
                if failed(w) || failed(x) {
                    return Err(format!("projection de la mémoire exécutable impossible ({})", std::io::Error::last_os_error()));
                }
                Ok(Chunk { write: w, exec: x, used: 0 })
            }
            None => {
                let p = unsafe { mmap(std::ptr::null_mut(), CHUNK, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) };
                if failed(p) {
                    return Err(format!("mémoire exécutable impossible ({})", std::io::Error::last_os_error()));
                }
                Ok(Chunk { write: p, exec: p, used: 0 })
            }
        }
    }
}

/// Code écrit par `write` et exécuté par `exec` (même mémoire physique) : caches de données et
/// d'instructions de l'ARM64 mis à jour. Rien à faire sur x86.
#[allow(unused_variables)]
unsafe fn flush(write: *const u8, exec: *const u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::asm;
        let ctr: u64;
        asm!("mrs {}, ctr_el0", out(reg) ctr);
        let dline = 4usize << ((ctr >> 16) & 0xF);
        let iline = 4usize << (ctr & 0xF);
        let mut a = write as usize & !(dline - 1);
        while a < write as usize + len {
            asm!("dc cvau, {}", in(reg) a);
            a += dline;
        }
        asm!("dsb ish");
        let mut a = exec as usize & !(iline - 1);
        while a < exec as usize + len {
            asm!("ic ivau, {}", in(reg) a);
            a += iline;
        }
        asm!("dsb ish");
        asm!("isb");
    }
}
