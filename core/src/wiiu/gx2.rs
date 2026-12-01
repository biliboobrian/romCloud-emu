use super::os::*;
pub struct Gx2 { pub screen: super::osscreen::Screen }
impl Gx2 {
    pub fn new(_: Option<&std::path::Path>) -> Gx2 { Gx2 { screen: Default::default() } }
    pub fn shown(&self, _k: usize) -> Option<(usize, usize, Vec<u32>)> { None }
    pub fn describe(&self) -> String { String::new() }
    pub fn flush(&mut self) {}
}
pub fn vsync(_os: &mut Os) {}
pub const TABLE: &[(&str, &str, Hle)] = &[];
