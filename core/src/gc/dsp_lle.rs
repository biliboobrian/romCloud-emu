//! DSP recompilé.
#[derive(Default)]
pub struct Lle;
impl Lle {
    pub fn boot(&mut self, _: &[u8], _: u16, _: u16) {}
    pub fn run(&mut self, _: u32, _: &mut [u8], _: &mut [u8]) {}
    pub fn take_irq(&mut self) -> bool { false }
    pub fn cpu_mbox_hi(&self) -> u16 { 0 }
    pub fn dsp_mbox_hi(&self) -> u16 { 0 }
    pub fn dsp_mbox_lo(&mut self) -> u16 { 0 }
    pub fn cpu_write_hi(&mut self, _: u16) {}
    pub fn cpu_write_lo(&mut self, _: u16) {}
    pub fn set_control(&mut self, _: u16) {}
}
