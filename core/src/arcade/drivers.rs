//! Table des pilotes. Un jeu : ses ROM (région, rang, taille, CRC) et la fonction de sa carte.
use super::neogeo::loader;
use super::{Driver, Load, Rom};

const fn rom(region: &'static str, name: &'static str, offset: usize, size: usize, crc: u32) -> Rom {
    Rom { region, name, offset, size, crc, load: Load::Plain }
}
const fn swap(region: &'static str, name: &'static str, offset: usize, size: usize, crc: u32) -> Rom {
    Rom { region, name, offset, size, crc, load: Load::Swap16 }
}
const fn half(region: &'static str, name: &'static str, offset: usize, size: usize, crc: u32) -> Rom {
    Rom { region, name, offset, size, crc, load: Load::Every2 }
}

const NEOGEO: &[&str] = &["neogeo.zip"];

pub static DRIVERS: &[Driver] = &[
    Driver {
        name: "mslug",
        title: "Metal Slug - Super Vehicle-001",
        needs: NEOGEO,
        roms: &[
            swap("p", "201-p1.p1", 0, 0x20_0000, 0x08d8_daa5),
            rom("s", "201-s1.s1", 0, 0x2_0000, 0x2f55_958d),
            rom("m", "201-m1.m1", 0, 0x2_0000, 0xc28b_3253),
            rom("va", "201-v1.v1", 0, 0x40_0000, 0x23d2_2ed1),
            rom("va", "201-v2.v2", 0x40_0000, 0x40_0000, 0x472c_f9db),
            half("c", "201-c1.c1", 0, 0x40_0000, 0x7281_3676),
            half("c", "201-c2.c2", 1, 0x40_0000, 0x96f6_2574),
            half("c", "201-c3.c3", 0x80_0000, 0x40_0000, 0x5121_456a),
            half("c", "201-c4.c4", 0x80_0001, 0x40_0000, 0xf4ad_59a3),
        ],
        // ROM P unique de 2 Mo : la moitié haute est la partie fixe.
        open: loader::open_swapped,
    },
    Driver {
        name: "mslug2",
        title: "Metal Slug 2 - Super Vehicle-001/II",
        needs: NEOGEO,
        roms: &[
            swap("p", "241-p1.p1", 0, 0x10_0000, 0x2a53_c5da),
            swap("p", "241-p2.sp2", 0x10_0000, 0x20_0000, 0x3888_3f44),
            rom("s", "241-s1.s1", 0, 0x2_0000, 0xf3d3_2f0f),
            rom("m", "241-m1.m1", 0, 0x2_0000, 0x9452_0ebd),
            rom("va", "241-v1.v1", 0, 0x40_0000, 0x99ec_20e8),
            rom("va", "241-v2.v2", 0x40_0000, 0x40_0000, 0xecb1_6799),
            half("c", "241-c1.c1", 0, 0x80_0000, 0x394b_5e0d),
            half("c", "241-c2.c2", 1, 0x80_0000, 0xe580_6221),
            half("c", "241-c3.c3", 0x100_0000, 0x80_0000, 0x9f6b_fa6f),
            half("c", "241-c4.c4", 0x100_0001, 0x80_0000, 0x7d3e_306f),
        ],
        open: loader::open_driver,
    },
    Driver {
        name: "mslug3",
        title: "Metal Slug 3",
        needs: NEOGEO,
        roms: &[
            rom("sma", "neo-sma", 0, 0x4_0000, 0x9cd5_5736),
            rom("p", "256-p1.p1", 0, 0x40_0000, 0xb07e_dfd5),
            rom("p", "256-p2.p2", 0x40_0000, 0x40_0000, 0x6097_c26b),
            rom("c", "256-c1.c1", 0, 0x80_0000, 0x5a79_c34e),
        ],
        open: loader::refuse_encrypted,
    },
];
