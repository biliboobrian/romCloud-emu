//! Systèmes de l'appli : extensions, boutons (bits du masque reçu par `Machine::run_frame`), touches par
//! défaut. Mêmes bits que l'application Android (romcloud-emu, app/.../EmuSystem.kt).
//!
//! Codes de touche : clavier = code de position (scancode, bit 8 : touche étendue), indépendant de la
//! disposition (AZERTY, QWERTY) ; manette = `PAD + n` (voir input.rs).
use crate::input::*;

pub struct Button {
    pub id: &'static str,
    pub label: &'static str,
    pub bit: u32,
}

pub struct System {
    /// Identifiant du moteur (core/src/system.rs).
    pub id: &'static str,
    pub name: &'static str,
    pub short: &'static str,
    pub extensions: &'static [&'static str],
    pub buttons: &'static [Button],
    pub keys: &'static [(u32, &'static str)],
    /// Rapport largeur / hauteur de l'image montrée.
    pub aspect: f32,
    /// Lissage par plans (sprites et décors séparés) possible.
    pub layers: bool,
    /// Écran tactile : moitié basse de l'image, commandée à la souris.
    pub touch: bool,
    /// Stick analogique gauche : x en bits 16-23, y en bits 24-31 (octets signés).
    pub analog: bool,
    /// Jeu sur disque, trop gros pour la mémoire : lu au fur et à mesure.
    pub disc: bool,
}

impl System {
    /// Image en 3D dessinée par le processeur graphique (résolution interne réglable).
    pub fn three_d(&self) -> bool {
        matches!(self.id, "n64" | "dc" | "gc" | "psp" | "psx" | "xbox" | "vita" | "saturn" | "wiiu")
    }

    /// Retouches des textures (images 2D, relief) : propres à la Nintendo 64.
    pub fn texture_options(&self) -> bool {
        self.id == "n64"
    }
}

const fn b(id: &'static str, label: &'static str, bit: u32) -> Button {
    Button { id, label, bit }
}

// Positions du clavier (QWERTY ; sur AZERTY ce sont les mêmes touches physiques).
const K_Q: u32 = 0x10;
const K_W: u32 = 0x11;
const K_I: u32 = 0x17;
const K_A: u32 = 0x1E;
const K_S: u32 = 0x1F;
const K_D: u32 = 0x20;
const K_J: u32 = 0x24;
const K_K: u32 = 0x25;
const K_L: u32 = 0x26;
const K_Z: u32 = 0x2C;
const K_X: u32 = 0x2D;
const K_C: u32 = 0x2E;
const K_ENTER: u32 = 0x1C;
const K_RSHIFT: u32 = 0x36;
const K_SPACE: u32 = 0x39;
const K_UP: u32 = 0x148;
const K_DOWN: u32 = 0x150;
const K_LEFT: u32 = 0x14B;
const K_RIGHT: u32 = 0x14D;

const ARROWS: [(u32, &str); 12] = [
    (K_UP, "UP"),
    (K_DOWN, "DOWN"),
    (K_LEFT, "LEFT"),
    (K_RIGHT, "RIGHT"),
    (PAD_UP, "UP"),
    (PAD_DOWN, "DOWN"),
    (PAD_LEFT, "LEFT"),
    (PAD_RIGHT, "RIGHT"),
    (PAD_LS_UP, "UP"),
    (PAD_LS_DOWN, "DOWN"),
    (PAD_LS_LEFT, "LEFT"),
    (PAD_LS_RIGHT, "RIGHT"),
];

macro_rules! keys {
    ($($k:expr => $b:expr),* $(,)?) => {{
        const K: &[(u32, &str)] = &[
            ARROWS[0], ARROWS[1], ARROWS[2], ARROWS[3], ARROWS[4], ARROWS[5],
            ARROWS[6], ARROWS[7], ARROWS[8], ARROWS[9], ARROWS[10], ARROWS[11],
            $(($k, $b)),*
        ];
        K
    }};
}

const GB_BUTTONS: &[Button] = &[
    b("A", "A", 0x01),
    b("B", "B", 0x02),
    b("SELECT", "Select", 0x04),
    b("START", "Start", 0x08),
    b("RIGHT", "Droite", 0x10),
    b("LEFT", "Gauche", 0x20),
    b("UP", "Haut", 0x40),
    b("DOWN", "Bas", 0x80),
];
const GB_KEYS: &[(u32, &str)] = keys! {
    PAD_A => "A", PAD_B => "B", PAD_X => "B", PAD_Y => "A", PAD_START => "START", PAD_BACK => "SELECT",
    K_X => "A", K_Z => "B", K_ENTER => "START", K_RSHIFT => "SELECT", K_SPACE => "SELECT",
};

pub const ALL: &[System] = &[
    System { id: "gb", name: "Game Boy", short: "GB", extensions: &["gb", "dmg", "sgb"], buttons: GB_BUTTONS, keys: GB_KEYS, aspect: 160.0 / 144.0, layers: false, touch: false, analog: false, disc: false },
    System { id: "gbc", name: "Game Boy Color", short: "GBC", extensions: &["gbc", "cgb"], buttons: GB_BUTTONS, keys: GB_KEYS, aspect: 160.0 / 144.0, layers: false, touch: false, analog: false, disc: false },
    System {
        id: "snes",
        name: "Super Nintendo",
        short: "SNES",
        extensions: &["sfc", "smc", "fig", "swc"],
        buttons: &[
            b("B", "B", 0x001),
            b("Y", "Y", 0x002),
            b("SELECT", "Select", 0x004),
            b("START", "Start", 0x008),
            b("UP", "Haut", 0x010),
            b("DOWN", "Bas", 0x020),
            b("LEFT", "Gauche", 0x040),
            b("RIGHT", "Droite", 0x080),
            b("A", "A", 0x100),
            b("X", "X", 0x200),
            b("L", "L", 0x400),
            b("R", "R", 0x800),
        ],
        // Par position : le bouton du bas de la manette est B, celui de droite A…
        keys: keys! {
            PAD_A => "B", PAD_B => "A", PAD_X => "Y", PAD_Y => "X", PAD_LB => "L", PAD_RB => "R",
            PAD_LT => "L", PAD_RT => "R", PAD_START => "START", PAD_BACK => "SELECT",
            K_Z => "B", K_X => "A", K_A => "Y", K_S => "X", K_Q => "L", K_W => "R", K_ENTER => "START", K_RSHIFT => "SELECT",
        },
        aspect: 4.0 / 3.0,
        layers: true,
        touch: false,
        analog: false,
        disc: false,
    },
    System {
        id: "md",
        name: "Mega Drive",
        short: "MD",
        extensions: &["md", "gen", "smd", "bin"],
        buttons: &[
            b("A", "A", 0x01),
            b("B", "B", 0x02),
            b("C", "C", 0x04),
            b("START", "Start", 0x08),
            b("UP", "Haut", 0x10),
            b("DOWN", "Bas", 0x20),
            b("LEFT", "Gauche", 0x40),
            b("RIGHT", "Droite", 0x80),
        ],
        // Par position : X, A, B de la manette (rangée gauche, bas, droite) pour A, B, C.
        keys: keys! {
            PAD_X => "A", PAD_A => "B", PAD_B => "C", PAD_Y => "A", PAD_RB => "C", PAD_START => "START",
            K_A => "A", K_Z => "A", K_S => "B", K_X => "B", K_D => "C", K_C => "C", K_ENTER => "START",
        },
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: false,
        disc: false,
    },
    System {
        id: "sms",
        name: "Master System",
        short: "SMS",
        extensions: &["sms"],
        buttons: &[
            b("UP", "Haut", 0x01),
            b("DOWN", "Bas", 0x02),
            b("LEFT", "Gauche", 0x04),
            b("RIGHT", "Droite", 0x08),
            b("B1", "1", 0x10),
            b("B2", "2", 0x20),
            b("PAUSE", "Pause", 0x40),
        ],
        keys: keys! {
            PAD_A => "B1", PAD_X => "B1", PAD_B => "B2", PAD_Y => "B2", PAD_START => "PAUSE",
            K_Z => "B1", K_X => "B2", K_ENTER => "PAUSE",
        },
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: false,
        disc: false,
    },
    System {
        id: "gg",
        name: "Game Gear",
        short: "GG",
        extensions: &["gg"],
        buttons: &[
            b("UP", "Haut", 0x01),
            b("DOWN", "Bas", 0x02),
            b("LEFT", "Gauche", 0x04),
            b("RIGHT", "Droite", 0x08),
            b("B1", "1", 0x10),
            b("B2", "2", 0x20),
            b("PAUSE", "Start", 0x40),
        ],
        keys: keys! {
            PAD_A => "B1", PAD_X => "B1", PAD_B => "B2", PAD_Y => "B2", PAD_START => "PAUSE",
            K_Z => "B1", K_X => "B2", K_ENTER => "PAUSE",
        },
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: false,
        disc: false,
    },
    System {
        id: "gx4000",
        name: "Amstrad GX4000",
        short: "GX4000",
        extensions: &["cpr"],
        buttons: &[
            b("UP", "Haut", 0x01),
            b("DOWN", "Bas", 0x02),
            b("LEFT", "Gauche", 0x04),
            b("RIGHT", "Droite", 0x08),
            b("B1", "1", 0x10),
            b("B2", "2", 0x20),
            b("PAUSE", "Pause", 0x40),
        ],
        keys: keys! {
            PAD_A => "B1", PAD_X => "B1", PAD_B => "B2", PAD_Y => "B2", PAD_START => "PAUSE",
            K_Z => "B1", K_X => "B2", K_ENTER => "PAUSE",
        },
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: false,
        disc: false,
    },
    System {
        id: "nes",
        name: "NES",
        short: "NES",
        extensions: &["nes"],
        buttons: &[
            b("A", "A", 0x01),
            b("B", "B", 0x02),
            b("SELECT", "Select", 0x04),
            b("START", "Start", 0x08),
            b("UP", "Haut", 0x10),
            b("DOWN", "Bas", 0x20),
            b("LEFT", "Gauche", 0x40),
            b("RIGHT", "Droite", 0x80),
        ],
        keys: keys! {
            PAD_A => "A", PAD_B => "B", PAD_X => "B", PAD_Y => "A", PAD_START => "START", PAD_BACK => "SELECT",
            K_X => "A", K_Z => "B", K_ENTER => "START", K_RSHIFT => "SELECT",
        },
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: false,
        disc: false,
    },
    System {
        id: "n64",
        name: "Nintendo 64",
        short: "N64",
        extensions: &["z64", "n64", "v64"],
        // Bits 0-13 : boutons (core/src/n64/bus.rs) ; 16-19 : stick analogique poussé à fond.
        buttons: &[
            b("A", "A", 1 << 0),
            b("B", "B", 1 << 1),
            b("Z", "Z", 1 << 2),
            b("START", "Start", 1 << 3),
            b("DUP", "Croix haut", 1 << 4),
            b("DDOWN", "Croix bas", 1 << 5),
            b("DLEFT", "Croix gauche", 1 << 6),
            b("DRIGHT", "Croix droite", 1 << 7),
            b("L", "L", 1 << 8),
            b("R", "R", 1 << 9),
            b("CU", "C haut", 1 << 10),
            b("CD", "C bas", 1 << 11),
            b("CL", "C gauche", 1 << 12),
            b("CR", "C droite", 1 << 13),
            b("LEFT", "Stick gauche", 1 << 16),
            b("RIGHT", "Stick droite", 1 << 17),
            b("UP", "Stick haut", 1 << 18),
            b("DOWN", "Stick bas", 1 << 19),
        ],
        keys: keys! {
            PAD_A => "A", PAD_X => "B", PAD_B => "CR", PAD_Y => "CU", PAD_LT => "Z", PAD_LB => "L",
            PAD_RB => "R", PAD_RT => "R", PAD_START => "START",
            PAD_RS_UP => "CU", PAD_RS_DOWN => "CD", PAD_RS_LEFT => "CL", PAD_RS_RIGHT => "CR",
            K_X => "A", K_Z => "B", K_A => "Z", K_S => "R", K_Q => "L",
            K_I => "CU", K_K => "CD", K_J => "CL", K_L => "CR", K_ENTER => "START",
        },
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: false,
        disc: false,
    },
    System {
        id: "nds",
        name: "Nintendo DS",
        short: "NDS",
        extensions: &["nds"],
        // Bits 0-11 : boutons (core/src/nds/mod.rs) ; 12-28 : stylet (`touch_mask`).
        buttons: &[
            b("A", "A", 1 << 0),
            b("B", "B", 1 << 1),
            b("SELECT", "Select", 1 << 2),
            b("START", "Start", 1 << 3),
            b("RIGHT", "Droite", 1 << 4),
            b("LEFT", "Gauche", 1 << 5),
            b("UP", "Haut", 1 << 6),
            b("DOWN", "Bas", 1 << 7),
            b("R", "R", 1 << 8),
            b("L", "L", 1 << 9),
            b("X", "X", 1 << 10),
            b("Y", "Y", 1 << 11),
        ],
        keys: keys! {
            PAD_A => "B", PAD_B => "A", PAD_X => "Y", PAD_Y => "X", PAD_LB => "L", PAD_RB => "R",
            PAD_LT => "L", PAD_RT => "R", PAD_START => "START", PAD_BACK => "SELECT",
            K_Z => "B", K_X => "A", K_A => "Y", K_S => "X", K_Q => "L", K_W => "R", K_ENTER => "START", K_RSHIFT => "SELECT",
        },
        aspect: 256.0 / 384.0,
        layers: false,
        touch: true,
        analog: false,
        disc: false,
    },
    System {
        id: "psx",
        name: "PlayStation",
        short: "PS1",
        extensions: &["chd", "cue", "m3u", "iso", "img", "psexe", "bin"],
        // Bits de core/src/psx/mod.rs.
        buttons: &[
            b("SELECT", "Select", 1 << 0),
            b("L3", "L3", 1 << 1),
            b("R3", "R3", 1 << 2),
            b("START", "Start", 1 << 3),
            b("UP", "Haut", 1 << 4),
            b("RIGHT", "Droite", 1 << 5),
            b("DOWN", "Bas", 1 << 6),
            b("LEFT", "Gauche", 1 << 7),
            b("L2", "L2", 1 << 8),
            b("R2", "R2", 1 << 9),
            b("L1", "L1", 1 << 10),
            b("R1", "R1", 1 << 11),
            b("TRIANGLE", "Triangle", 1 << 12),
            b("CIRCLE", "Rond", 1 << 13),
            b("CROSS", "Croix", 1 << 14),
            b("SQUARE", "Carré", 1 << 15),
        ],
        // Par position. Le stick gauche n'est pas associé à la croix : il est envoyé tel quel.
        keys: &[
            (K_UP, "UP"), (K_DOWN, "DOWN"), (K_LEFT, "LEFT"), (K_RIGHT, "RIGHT"),
            (PAD_UP, "UP"), (PAD_DOWN, "DOWN"), (PAD_LEFT, "LEFT"), (PAD_RIGHT, "RIGHT"),
            (PAD_A, "CROSS"), (PAD_B, "CIRCLE"), (PAD_X, "SQUARE"), (PAD_Y, "TRIANGLE"),
            (PAD_LB, "L1"), (PAD_RB, "R1"), (PAD_LT, "L2"), (PAD_RT, "R2"), (PAD_L3, "L3"), (PAD_R3, "R3"),
            (PAD_START, "START"), (PAD_BACK, "SELECT"),
            (K_Z, "CROSS"), (K_X, "CIRCLE"), (K_A, "SQUARE"), (K_S, "TRIANGLE"), (K_Q, "L1"), (K_W, "R1"),
            (K_D, "L2"), (K_C, "R2"), (K_ENTER, "START"), (K_RSHIFT, "SELECT"),
        ],
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: true,
        disc: true,
    },
    System {
        id: "arcade",
        name: "Arcade (Neo Geo…)",
        short: "Arcade",
        // Archives .zip reconnues à leur contenu.
        extensions: &[],
        buttons: &[
            b("UP", "Haut", 1 << 0),
            b("DOWN", "Bas", 1 << 1),
            b("LEFT", "Gauche", 1 << 2),
            b("RIGHT", "Droite", 1 << 3),
            b("A", "A", 1 << 4),
            b("B", "B", 1 << 5),
            b("C", "C", 1 << 6),
            b("D", "D", 1 << 7),
            b("START", "Start", 1 << 8),
            b("COIN", "Pièce", 1 << 9),
            b("SERVICE", "Service", 1 << 10),
            b("TEST", "Test", 1 << 11),
        ],
        keys: keys! {
            PAD_A => "A", PAD_B => "B", PAD_X => "C", PAD_Y => "D", PAD_START => "START", PAD_BACK => "COIN",
            K_Z => "A", K_X => "B", K_A => "C", K_S => "D", K_ENTER => "START", K_RSHIFT => "COIN",
        },
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: false,
        disc: false,
    },
    System {
        id: "psp",
        name: "PSP",
        short: "PSP",
        extensions: &["iso", "cso", "chd", "pbp", "elf", "prx"],
        // Bits de la console (core/src/psp).
        buttons: &[
            b("SELECT", "Select", 0x1),
            b("START", "Start", 0x8),
            b("UP", "Haut", 0x10),
            b("RIGHT", "Droite", 0x20),
            b("DOWN", "Bas", 0x40),
            b("LEFT", "Gauche", 0x80),
            b("L1", "L", 0x100),
            b("R1", "R", 0x200),
            b("TRIANGLE", "Triangle", 0x1000),
            b("CIRCLE", "Rond", 0x2000),
            b("CROSS", "Croix", 0x4000),
            b("SQUARE", "Carré", 0x8000),
        ],
        keys: &[
            (K_UP, "UP"), (K_DOWN, "DOWN"), (K_LEFT, "LEFT"), (K_RIGHT, "RIGHT"),
            (PAD_UP, "UP"), (PAD_DOWN, "DOWN"), (PAD_LEFT, "LEFT"), (PAD_RIGHT, "RIGHT"),
            (PAD_A, "CROSS"), (PAD_B, "CIRCLE"), (PAD_X, "SQUARE"), (PAD_Y, "TRIANGLE"),
            (PAD_LB, "L1"), (PAD_RB, "R1"), (PAD_START, "START"), (PAD_BACK, "SELECT"),
            (K_Z, "CROSS"), (K_X, "CIRCLE"), (K_A, "SQUARE"), (K_S, "TRIANGLE"), (K_Q, "L1"), (K_W, "R1"),
            (K_ENTER, "START"), (K_RSHIFT, "SELECT"),
        ],
        aspect: 480.0 / 272.0,
        layers: false,
        touch: false,
        analog: true,
        disc: true,
    },
    System {
        id: "xbox",
        name: "Xbox",
        short: "Xbox",
        extensions: &["iso", "xiso", "chd", "xbe"],
        // Bits de core/src/xbox ; 16-23 : sticks poussés à fond.
        buttons: &[
            b("DUP", "Croix haut", 1 << 0),
            b("DDOWN", "Croix bas", 1 << 1),
            b("DLEFT", "Croix gauche", 1 << 2),
            b("DRIGHT", "Croix droite", 1 << 3),
            b("START", "Start", 1 << 4),
            b("BACK", "Back", 1 << 5),
            b("L3", "Stick gauche enfoncé", 1 << 6),
            b("R3", "Stick droit enfoncé", 1 << 7),
            b("A", "A", 1 << 8),
            b("B", "B", 1 << 9),
            b("X", "X", 1 << 10),
            b("Y", "Y", 1 << 11),
            b("BLACK", "Noir", 1 << 12),
            b("WHITE", "Blanc", 1 << 13),
            b("LT", "Gâchette gauche", 1 << 14),
            b("RT", "Gâchette droite", 1 << 15),
            b("UP", "Stick gauche haut", 1 << 16),
            b("DOWN", "Stick gauche bas", 1 << 17),
            b("LEFT", "Stick gauche gauche", 1 << 18),
            b("RIGHT", "Stick gauche droite", 1 << 19),
            b("RUP", "Stick droit haut", 1 << 20),
            b("RDOWN", "Stick droit bas", 1 << 21),
            b("RLEFT", "Stick droit gauche", 1 << 22),
            b("RRIGHT", "Stick droit droite", 1 << 23),
        ],
        keys: &[
            (K_UP, "UP"), (K_DOWN, "DOWN"), (K_LEFT, "LEFT"), (K_RIGHT, "RIGHT"),
            (PAD_LS_UP, "UP"), (PAD_LS_DOWN, "DOWN"), (PAD_LS_LEFT, "LEFT"), (PAD_LS_RIGHT, "RIGHT"),
            (PAD_RS_UP, "RUP"), (PAD_RS_DOWN, "RDOWN"), (PAD_RS_LEFT, "RLEFT"), (PAD_RS_RIGHT, "RRIGHT"),
            (PAD_UP, "DUP"), (PAD_DOWN, "DDOWN"), (PAD_LEFT, "DLEFT"), (PAD_RIGHT, "DRIGHT"),
            (PAD_A, "A"), (PAD_B, "B"), (PAD_X, "X"), (PAD_Y, "Y"), (PAD_LB, "WHITE"), (PAD_RB, "BLACK"),
            (PAD_LT, "LT"), (PAD_RT, "RT"), (PAD_L3, "L3"), (PAD_R3, "R3"), (PAD_START, "START"), (PAD_BACK, "BACK"),
            (K_I, "RUP"), (K_K, "RDOWN"), (K_J, "RLEFT"), (K_L, "RRIGHT"),
            (K_Z, "A"), (K_X, "B"), (K_A, "X"), (K_S, "Y"), (K_Q, "LT"), (K_W, "RT"), (K_ENTER, "START"), (K_RSHIFT, "BACK"),
        ],
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: false,
        disc: true,
    },
    System {
        id: "gba",
        name: "Game Boy Advance",
        short: "GBA",
        extensions: &["gba", "agb"],
        buttons: &[
            b("A", "A", 1 << 0),
            b("B", "B", 1 << 1),
            b("SELECT", "Select", 1 << 2),
            b("START", "Start", 1 << 3),
            b("RIGHT", "Droite", 1 << 4),
            b("LEFT", "Gauche", 1 << 5),
            b("UP", "Haut", 1 << 6),
            b("DOWN", "Bas", 1 << 7),
            b("R", "R", 1 << 8),
            b("L", "L", 1 << 9),
        ],
        keys: keys! {
            PAD_A => "A", PAD_B => "B", PAD_X => "B", PAD_Y => "A", PAD_LB => "L", PAD_RB => "R", PAD_LT => "L", PAD_RT => "R",
            PAD_START => "START", PAD_BACK => "SELECT",
            K_X => "A", K_Z => "B", K_A => "L", K_S => "R", K_ENTER => "START", K_RSHIFT => "SELECT",
        },
        aspect: 240.0 / 160.0,
        layers: false,
        touch: false,
        analog: false,
        disc: false,
    },
    System {
        id: "dc",
        name: "Dreamcast",
        short: "DC",
        extensions: &["gdi", "chd", "cue", "elf"],
        buttons: &[
            b("A", "A", 1 << 0),
            b("B", "B", 1 << 1),
            b("X", "X", 1 << 2),
            b("Y", "Y", 1 << 3),
            b("START", "Start", 1 << 4),
            b("UP", "Haut", 1 << 5),
            b("DOWN", "Bas", 1 << 6),
            b("LEFT", "Gauche", 1 << 7),
            b("RIGHT", "Droite", 1 << 8),
            b("L", "Gâchette gauche", 1 << 9),
            b("R", "Gâchette droite", 1 << 10),
        ],
        keys: &[
            (K_UP, "UP"), (K_DOWN, "DOWN"), (K_LEFT, "LEFT"), (K_RIGHT, "RIGHT"),
            (PAD_UP, "UP"), (PAD_DOWN, "DOWN"), (PAD_LEFT, "LEFT"), (PAD_RIGHT, "RIGHT"),
            (PAD_A, "A"), (PAD_B, "B"), (PAD_X, "X"), (PAD_Y, "Y"), (PAD_LT, "L"), (PAD_RT, "R"), (PAD_LB, "L"), (PAD_RB, "R"),
            (PAD_START, "START"),
            (K_Z, "A"), (K_X, "B"), (K_A, "X"), (K_S, "Y"), (K_Q, "L"), (K_W, "R"), (K_ENTER, "START"),
        ],
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: true,
        disc: true,
    },
    System {
        id: "saturn",
        name: "Saturn",
        short: "Saturn",
        extensions: &["chd", "cue", "m3u", "iso"],
        buttons: &[
            b("UP", "Haut", 1 << 0),
            b("DOWN", "Bas", 1 << 1),
            b("LEFT", "Gauche", 1 << 2),
            b("RIGHT", "Droite", 1 << 3),
            b("START", "Start", 1 << 4),
            b("A", "A", 1 << 5),
            b("B", "B", 1 << 6),
            b("C", "C", 1 << 7),
            b("X", "X", 1 << 8),
            b("Y", "Y", 1 << 9),
            b("Z", "Z", 1 << 10),
            b("L", "L", 1 << 11),
            b("R", "R", 1 << 12),
        ],
        keys: keys! {
            PAD_X => "A", PAD_A => "B", PAD_B => "C", PAD_Y => "Y", PAD_LB => "X", PAD_RB => "Z", PAD_LT => "L", PAD_RT => "R",
            PAD_START => "START",
            K_Z => "A", K_X => "B", K_C => "C", K_A => "X", K_S => "Y", K_D => "Z", K_Q => "L", K_W => "R", K_ENTER => "START",
        },
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: false,
        disc: true,
    },
    System {
        id: "gc",
        name: "GameCube",
        short: "GC",
        extensions: &["iso", "gcm", "rvz", "wia", "ciso", "chd", "dol", "elf"],
        // Bits de core/src/gc/si.rs ; bits 16-31 : stick gauche (octets signés, sans bit commun entre deux sens).
        buttons: &[
            b("A", "A", 1),
            b("B", "B", 2),
            b("X", "X", 4),
            b("Y", "Y", 8),
            b("START", "Start", 16),
            b("DUP", "Croix haut", 32),
            b("DDOWN", "Croix bas", 64),
            b("DLEFT", "Croix gauche", 128),
            b("DRIGHT", "Croix droite", 256),
            b("L", "L", 512),
            b("R", "R", 1024),
            b("Z", "Z", 2048),
            b("CU", "C haut", 4096),
            b("CD", "C bas", 8192),
            b("CL", "C gauche", 16384),
            b("CR", "C droite", 32768),
            b("RIGHT", "Stick droite", 0x7E << 16),
            b("LEFT", "Stick gauche", 0x80 << 16),
            b("DOWN", "Stick bas", 0x7E << 24),
            b("UP", "Stick haut", 0x80 << 24),
        ],
        keys: &[
            (K_UP, "UP"), (K_DOWN, "DOWN"), (K_LEFT, "LEFT"), (K_RIGHT, "RIGHT"),
            (PAD_UP, "DUP"), (PAD_DOWN, "DDOWN"), (PAD_LEFT, "DLEFT"), (PAD_RIGHT, "DRIGHT"),
            (PAD_RS_UP, "CU"), (PAD_RS_DOWN, "CD"), (PAD_RS_LEFT, "CL"), (PAD_RS_RIGHT, "CR"),
            (PAD_A, "A"), (PAD_X, "B"), (PAD_B, "X"), (PAD_Y, "Y"), (PAD_LB, "Z"), (PAD_RB, "Z"), (PAD_LT, "L"), (PAD_RT, "R"),
            (PAD_START, "START"),
            (K_X, "A"), (K_Z, "B"), (K_S, "X"), (K_A, "Y"), (K_Q, "L"), (K_W, "R"), (K_D, "Z"),
            (K_I, "CU"), (K_K, "CD"), (K_J, "CL"), (K_L, "CR"), (K_ENTER, "START"),
        ],
        aspect: 4.0 / 3.0,
        layers: false,
        touch: false,
        analog: true,
        disc: true,
    },
    System {
        id: "ngp",
        name: "Neo Geo Pocket",
        short: "NGP",
        extensions: &["ngp", "ngc", "npc"],
        buttons: &[
            b("UP", "Haut", 0x01),
            b("DOWN", "Bas", 0x02),
            b("LEFT", "Gauche", 0x04),
            b("RIGHT", "Droite", 0x08),
            b("A", "A", 0x10),
            b("B", "B", 0x20),
            b("OPTION", "Option", 0x40),
        ],
        keys: keys! {
            PAD_A => "A", PAD_X => "A", PAD_B => "B", PAD_Y => "B", PAD_START => "OPTION",
            K_Z => "A", K_X => "B", K_ENTER => "OPTION",
        },
        aspect: 160.0 / 152.0,
        layers: false,
        touch: false,
        analog: false,
        disc: false,
    },
    System {
        id: "vita",
        name: "PS Vita",
        short: "Vita",
        extensions: &["vpk", "velf", "elf"],
        // Bits de core/src/vita ; 13-22 : stick gauche (5 bits signés, sans bit commun entre deux sens).
        buttons: &[
            b("SELECT", "Select", 1 << 0),
            b("START", "Start", 1 << 1),
            b("UP", "Haut", 1 << 2),
            b("RIGHT", "Droite", 1 << 3),
            b("DOWN", "Bas", 1 << 4),
            b("LEFT", "Gauche", 1 << 5),
            b("L1", "L", 1 << 6),
            b("R1", "R", 1 << 7),
            b("TRIANGLE", "Triangle", 1 << 8),
            b("CIRCLE", "Rond", 1 << 9),
            b("CROSS", "Croix", 1 << 10),
            b("SQUARE", "Carré", 1 << 11),
            b("SRIGHT", "Stick droite", 0x0F << 13),
            b("SLEFT", "Stick gauche", 0x10 << 13),
            b("SDOWN", "Stick bas", 0x0F << 18),
            b("SUP", "Stick haut", 0x10 << 18),
        ],
        keys: &[
            (K_UP, "UP"), (K_DOWN, "DOWN"), (K_LEFT, "LEFT"), (K_RIGHT, "RIGHT"),
            (PAD_UP, "UP"), (PAD_DOWN, "DOWN"), (PAD_LEFT, "LEFT"), (PAD_RIGHT, "RIGHT"),
            (PAD_LS_UP, "SUP"), (PAD_LS_DOWN, "SDOWN"), (PAD_LS_LEFT, "SLEFT"), (PAD_LS_RIGHT, "SRIGHT"),
            (PAD_A, "CROSS"), (PAD_B, "CIRCLE"), (PAD_X, "SQUARE"), (PAD_Y, "TRIANGLE"), (PAD_LB, "L1"), (PAD_RB, "R1"),
            (PAD_START, "START"), (PAD_BACK, "SELECT"),
            (K_I, "SUP"), (K_K, "SDOWN"), (K_J, "SLEFT"), (K_L, "SRIGHT"),
            (K_Z, "CROSS"), (K_X, "CIRCLE"), (K_A, "SQUARE"), (K_S, "TRIANGLE"), (K_Q, "L1"), (K_W, "R1"),
            (K_ENTER, "START"), (K_RSHIFT, "SELECT"),
        ],
        aspect: 960.0 / 544.0,
        layers: false,
        touch: true,
        analog: false,
        disc: true,
    },
    System {
        id: "wiiu",
        name: "Wii U",
        short: "Wii U",
        extensions: &["rpx", "wuhb", "elf"],
        // Bits de core/src/wiiu ; 16-31 : sticks (quartets signés, sans bit commun entre deux sens).
        buttons: &[
            b("A", "A", 1),
            b("B", "B", 2),
            b("X", "X", 4),
            b("Y", "Y", 8),
            b("PLUS", "Plus", 16),
            b("MINUS", "Moins", 32),
            b("DUP", "Croix haut", 64),
            b("DDOWN", "Croix bas", 128),
            b("DLEFT", "Croix gauche", 256),
            b("DRIGHT", "Croix droite", 512),
            b("L", "L", 1024),
            b("R", "R", 2048),
            b("ZL", "ZL", 4096),
            b("ZR", "ZR", 8192),
            b("HOME", "Home", 16384),
            b("RIGHT", "Stick gauche droite", 6 << 16),
            b("LEFT", "Stick gauche gauche", 9 << 16),
            b("DOWN", "Stick gauche bas", 6 << 20),
            b("UP", "Stick gauche haut", 9 << 20),
            b("RRIGHT", "Stick droit droite", 6 << 24),
            b("RLEFT", "Stick droit gauche", 9 << 24),
            b("RDOWN", "Stick droit bas", 6 << 28),
            b("RUP", "Stick droit haut", 9 << 28),
        ],
        keys: &[
            (K_UP, "UP"), (K_DOWN, "DOWN"), (K_LEFT, "LEFT"), (K_RIGHT, "RIGHT"),
            (PAD_UP, "DUP"), (PAD_DOWN, "DDOWN"), (PAD_LEFT, "DLEFT"), (PAD_RIGHT, "DRIGHT"),
            (PAD_LS_UP, "UP"), (PAD_LS_DOWN, "DOWN"), (PAD_LS_LEFT, "LEFT"), (PAD_LS_RIGHT, "RIGHT"),
            (PAD_RS_UP, "RUP"), (PAD_RS_DOWN, "RDOWN"), (PAD_RS_LEFT, "RLEFT"), (PAD_RS_RIGHT, "RRIGHT"),
            (PAD_A, "B"), (PAD_B, "A"), (PAD_X, "Y"), (PAD_Y, "X"), (PAD_LB, "L"), (PAD_RB, "R"), (PAD_LT, "ZL"), (PAD_RT, "ZR"),
            (PAD_START, "PLUS"), (PAD_BACK, "MINUS"),
            (K_I, "RUP"), (K_K, "RDOWN"), (K_J, "RLEFT"), (K_L, "RRIGHT"),
            (K_Z, "B"), (K_X, "A"), (K_A, "Y"), (K_S, "X"), (K_Q, "L"), (K_W, "R"), (K_ENTER, "PLUS"), (K_RSHIFT, "MINUS"),
        ],
        aspect: 1280.0 / 720.0,
        layers: false,
        touch: true,
        analog: false,
        disc: true,
    },
];

/// Bits du stylet posé en (x, y) de l'écran tactile (0 à 1).
pub fn touch_mask(sys: &System, x: f32, y: f32) -> u32 {
    let p = |v: f32, n: f32| (v * n).clamp(0.0, n - 1.0) as u32;
    if sys.id == "wiiu" {
        return 1 << 15 | p(x, 256.0) << 16 | p(y, 256.0) << 24;
    }
    if sys.id == "vita" {
        return 1 << 12 | p(x, 1024.0) << 13 | p(y, 512.0) << 23;
    }
    1 << 12 | p(x, 256.0) << 13 | p(y, 192.0) << 21
}


pub fn by_id(id: &str) -> Option<&'static System> {
    ALL.iter().find(|s| s.id == id)
}

/// Système reconnu d'après l'extension (minuscules, sans le point).
pub fn for_extension(ext: &str) -> Option<&'static System> {
    let ext = ext.to_ascii_lowercase();
    ALL.iter().find(|s| s.extensions.contains(&ext.as_str()))
}

impl System {
    pub fn button(&self, id: &str) -> Option<&Button> {
        self.buttons.iter().find(|b| b.id == id)
    }
}

/// Filtres d'agrandissement (indices de `romcloud_emu::filter::Filter::from_index`).
pub const FILTERS: &[&str] = &["Aucun (plus proche voisin)", "Scale2x", "Scale3x", "Scale4x", "xBRZ ×2", "xBRZ ×3", "xBRZ ×4", "xBRZ ×5", "xBRZ ×6"];
/// Images en 3D (Nintendo 64) : pas de Scale×N ni de xBRZ (faits pour les dessins en pixels, ils
/// déforment la 3D et coûtent cher). Indices : 0 aucun, 1 bilinéaire (écran), 2 à 6 plus proche voisin
/// ×2 à ×6 (moteur, filtres 20 à 24) suivi du bilinéaire de l'écran.
pub const FILTERS_3D: &[&str] = &[
    "Aucun (plus proche voisin)",
    "Bilinéaire",
    "Plus proche voisin ×2 + bilinéaire",
    "Plus proche voisin ×3 + bilinéaire",
    "Plus proche voisin ×4 + bilinéaire",
    "Plus proche voisin ×5 + bilinéaire",
    "Plus proche voisin ×6 + bilinéaire",
];

/// Résolutions internes (images en 3D) : facteurs et noms.
pub const SCALES: &[(u32, &str)] = &[
    (1, "×1 (résolution de la console)"),
    (2, "×2"),
    (4, "×4"),
    (6, "×6"),
    (8, "×8"),
];

/// xBRZ sur chaque plan, indices 9 à 13.
pub const LAYER_FILTERS: &[&str] = &["xBRZ ×2 par plans", "xBRZ ×3 par plans", "xBRZ ×4 par plans", "xBRZ ×5 par plans", "xBRZ ×6 par plans"];
