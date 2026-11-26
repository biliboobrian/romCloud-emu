//! Super Nintendo : processeur 65816, bus (cartouche, DMA, HDMA), vidéo, son (SPC700 et DSP).
//! Première étape : interpréteur de référence ; le recompilateur du 65816 viendra ensuite.
pub mod bus;
pub mod cpu;
pub mod dsp;
pub mod ppu;
pub mod spc;

use std::path::{Path, PathBuf};

use crate::system::{Machine, SystemInfo};
use bus::Bus;
use cpu::{Bus65, Cpu, Exec};

pub struct Snes {
    pub cpu: Cpu,
    pub bus: Bus,
    pub dir: Option<PathBuf>,
    pub instructions: u64,
}

impl Snes {
    pub fn new(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<Snes>, String> {
        let bus = Bus::new(rom)?;
        let mut s = Box::new(Snes { cpu: Cpu::new(), bus, dir: dir.map(Path::to_path_buf), instructions: 0 });
        let lo = s.bus.peek(0xFFFC) as u16;
        let hi = s.bus.peek(0xFFFD) as u16;
        s.cpu.pc = lo | (hi << 8);
        if let Some(save) = s.save_path().and_then(|p| std::fs::read(p).ok()) {
            s.load_ram(&save);
        }
        Ok(s)
    }

    pub fn title(&self) -> String {
        self.bus.title()
    }

    fn save_path(&self) -> Option<PathBuf> {
        if self.bus.sram.is_empty() {
            return None;
        }
        self.dir.as_ref().map(|d| d.join("cartouche.srm"))
    }

    /// Une instruction, ou une interruption, ou une attente (WAI).
    fn exec(&mut self) {
        if self.bus.nmi_pending {
            self.bus.nmi_pending = false;
            self.cpu.wai = 0;
            Exec { cpu: &mut self.cpu, bus: &mut self.bus }.interrupt(0xFFEA, 0xFFFA, false);
        } else if self.bus.irq_flag && self.bus.nmitimen & 0x30 != 0 && (self.cpu.p & cpu::I == 0 || self.cpu.wai != 0) {
            self.cpu.wai = 0;
            if self.cpu.p & cpu::I == 0 {
                Exec { cpu: &mut self.cpu, bus: &mut self.bus }.interrupt(0xFFEE, 0xFFFE, false);
            }
        } else if self.cpu.wai != 0 || self.cpu.stp != 0 {
            self.bus.idle();
        } else {
            Exec { cpu: &mut self.cpu, bus: &mut self.bus }.step();
            self.instructions += 1;
        }
        self.bus.apu.run();
    }
}

impl Machine for Snes {
    fn info(&self) -> SystemInfo {
        SystemInfo {
            width: ppu::WIDTH as u32,
            height: ppu::HEIGHT as u32,
            fps: if self.bus.pal { 21_281_370.0 / (1364.0 * 312.0) } else { 21_477_272.0 / (1364.0 * 262.0) },
            sample_rate: dsp::SAMPLE_RATE,
        }
    }

    fn run_frame(&mut self, buttons: u32) {
        self.bus.set_buttons(buttons);
        self.bus.frame_ready = false;
        let budget = bus::LINE_CYCLES as u64 * self.bus.lines() as u64 + 10_000;
        let start = self.bus.clock;
        while !self.bus.frame_ready && self.bus.clock - start < budget {
            self.exec();
        }
    }

    fn frame(&self) -> &[u32] {
        &self.bus.ppu.frame
    }

    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.bus.apu.dsp.samples);
    }

    fn save_ram(&self) -> Option<Vec<u8>> {
        if self.bus.sram.is_empty() {
            None
        } else {
            Some(self.bus.sram.clone())
        }
    }

    fn load_ram(&mut self, data: &[u8]) {
        let n = data.len().min(self.bus.sram.len());
        self.bus.sram[..n].copy_from_slice(&data[..n]);
    }

    fn precompile(&mut self) -> usize {
        0
    }

    fn flush(&mut self) {
        if self.bus.sram_dirty {
            if let (Some(path), Some(data)) = (self.save_path(), self.save_ram()) {
                let tmp = path.with_extension("tmp");
                if std::fs::write(&tmp, &data).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
                    self.bus.sram_dirty = false;
                }
            }
        }
    }

    fn stats(&self) -> String {
        format!(
            "{} ({}) : {} instructions interprétées ; horloge {} cycles, SPC700 {} cycles",
            self.title(),
            if self.bus.pal { "PAL" } else { "NTSC" },
            self.instructions,
            self.bus.clock,
            self.bus.apu.total
        )
    }
}
