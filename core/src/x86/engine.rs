use super::*;
pub struct Engine;
impl Engine {
    pub fn new(_: &mut Cpu, _: Option<&std::path::Path>, _: u64) -> Result<Engine, String> {
        Ok(Engine)
    }
    pub fn run_one(&mut self, c: &mut Cpu) -> R<()> {
        c.step()
    }
}
