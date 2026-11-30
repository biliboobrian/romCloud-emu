//! Table des pilotes. Un jeu : ses ROM (région, rang, taille, CRC) et la fonction de sa carte.
use super::neogeo::loader;
use super::{exidy, gridlee, Driver, Load, Rom};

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
    Driver {
        name: "gridlee",
        title: "Gridlee",
        needs: &[],
        roms: &[
            rom("main", "gridfnla.bin", 0xa000, 0x1000, 0x1c43539e),
            rom("main", "gridfnlb.bin", 0xb000, 0x1000, 0xc48b91b8),
            rom("main", "gridfnlc.bin", 0xc000, 0x1000, 0x6ad436dd),
            rom("main", "gridfnld.bin", 0xd000, 0x1000, 0xf7188ddb),
            rom("main", "gridfnle.bin", 0xe000, 0x1000, 0xd5330bee),
            rom("main", "gridfnlf.bin", 0xf000, 0x1000, 0x695d16a3),
            rom("gfx", "gridpix0.bin", 0x0, 0x1000, 0xe6ea15ae),
            rom("gfx", "gridpix1.bin", 0x1000, 0x1000, 0xd722f459),
            rom("gfx", "gridpix2.bin", 0x2000, 0x1000, 0x1e99143c),
            rom("gfx", "gridpix3.bin", 0x3000, 0x1000, 0x274342a0),
            rom("prom", "grdrprom.bin", 0x0, 0x800, 0xf28f87ed),
            rom("prom", "grdgprom.bin", 0x800, 0x800, 0x921b0328),
            rom("prom", "grdbprom.bin", 0x1000, 0x800, 0x04350348),
        ],
        open: gridlee::open,
    },
    Driver {
        name: "sidetrac",
        title: "Side Trak",
        needs: &[],
        roms: &[
            rom("main", "stl8a-1", 0x2800, 0x800, 0xe41750ff),
            rom("main", "stl7a-2", 0x3000, 0x800, 0x57fb28dc),
            rom("main", "stl6a-2", 0x3800, 0x800, 0x4226d469),
            rom("main", "stl9c-1", 0x4800, 0x400, 0x08710a84),
            rom("gfx", "stl11d", 0x0, 0x200, 0x3bd1acc1),
        ],
        open: exidy::open,
    },
    Driver {
        name: "targ",
        title: "Targ",
        needs: &[],
        roms: &[
            rom("main", "hrl_10a1.10a", 0x1800, 0x800, 0x969744e1),
            rom("main", "hrl_9a1.9a", 0x2000, 0x800, 0xa177a72d),
            rom("main", "hrl_8a1.8a", 0x2800, 0x800, 0x6e6928a5),
            rom("main", "hrl_7a4.7a", 0x3000, 0x800, 0xe2f37f93),
            rom("main", "hrl_6a3.6a", 0x3800, 0x800, 0xa60a1bfc),
            rom("gfx", "hrl_11d-1.11d", 0x0, 0x400, 0x9f03513e),
            rom("prom", "hra2b-1", 0x0, 0x20, 0x38e8024b),
        ],
        open: exidy::open,
    },
    Driver {
        name: "spectar",
        title: "Spectar",
        needs: &[],
        roms: &[
            rom("main", "spl11a-3.11a", 0x1000, 0x800, 0x08880aff),
            rom("main", "spl10a-2.10a", 0x1800, 0x800, 0xfca667c1),
            rom("main", "spl9a-3.9a", 0x2000, 0x800, 0x9d4ce8ba),
            rom("main", "spl8a-2.8a", 0x2800, 0x800, 0xcfacbadf),
            rom("main", "spl7a-2.7a", 0x3000, 0x800, 0x4c4741ff),
            rom("main", "spl6a-2.6a", 0x3800, 0x800, 0x0cb46b25),
            rom("gfx", "hrl11d-2.11d", 0x0, 0x800, 0xc55b645d),
        ],
        open: exidy::open,
    },
];
