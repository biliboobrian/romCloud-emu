package com.romcloud.emu

import android.view.KeyEvent

/** Bouton d'un système : identifiant, libellé, bit dans le masque envoyé au moteur. */
data class PadButton(val id: String, val label: String, val bit: Int)

/**
 * Manette virtuelle d'un système : croix, boutons d'action (de gauche à droite), boutons du milieu
 * (Select, Start…), gâchettes. Les identifiants sont ceux de [EmuSystem.buttons].
 */
data class PadLayout(
    val dpad: Boolean = true,
    val face: List<String>,
    val center: List<String> = emptyList(),
    val shoulders: List<String> = emptyList(),
)

/**
 * Système émulé. Ajouter une console : une entrée dans [Systems.all] (identifiant du moteur, extensions,
 * boutons et leurs bits, manette virtuelle, touches par défaut) et son module dans core/ (Rust).
 */
data class EmuSystem(
    /** Identifiant, aussi celui du moteur (core/src/system.rs). */
    val id: String,
    val name: String,
    val shortName: String,
    /** Extensions de fichier reconnues (sans le point, minuscules). */
    val extensions: List<String>,
    val buttons: List<PadButton>,
    val pad: PadLayout,
    /** Touches des manettes physiques par défaut : code de touche → bouton. */
    val defaultKeys: Map<Int, String>,
    /** Rapport largeur / hauteur de l'image. */
    val aspect: Float,
    /** Code traduit en natif ; sinon le jeu tourne sur l'interpréteur (recompilateur à venir). */
    val recompiled: Boolean = false,
    /** Écran tactile : moitié basse de l'image (Nintendo DS), ou toute l'image ([touchFull], PS Vita). */
    val touch: Boolean = false,
    val touchFull: Boolean = false,
    /** Stick analogique gauche : x en bits 16-23, y en bits 24-31 (octets signés). */
    val analog: Boolean = false,
) {
    fun button(id: String) = buttons.firstOrNull { it.id == id }
}

object Systems {
    private val gameBoyButtons = listOf(
        PadButton("A", "A", 0x01),
        PadButton("B", "B", 0x02),
        PadButton("SELECT", "SELECT", 0x04),
        PadButton("START", "START", 0x08),
        PadButton("RIGHT", "→", 0x10),
        PadButton("LEFT", "←", 0x20),
        PadButton("UP", "↑", 0x40),
        PadButton("DOWN", "↓", 0x80),
    )
    private val gameBoyKeys = mapOf(
        KeyEvent.KEYCODE_BUTTON_A to "A",
        KeyEvent.KEYCODE_BUTTON_B to "B",
        KeyEvent.KEYCODE_BUTTON_X to "B",
        KeyEvent.KEYCODE_BUTTON_Y to "A",
        KeyEvent.KEYCODE_BUTTON_START to "START",
        KeyEvent.KEYCODE_BUTTON_SELECT to "SELECT",
        KeyEvent.KEYCODE_DPAD_UP to "UP",
        KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
        KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
        KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
        // Clavier
        KeyEvent.KEYCODE_X to "A",
        KeyEvent.KEYCODE_Z to "B",
        KeyEvent.KEYCODE_W to "B",
        KeyEvent.KEYCODE_ENTER to "START",
        KeyEvent.KEYCODE_SHIFT_RIGHT to "SELECT",
        KeyEvent.KEYCODE_SPACE to "SELECT",
    )
    private val gameBoyPad = PadLayout(face = listOf("B", "A"), center = listOf("SELECT", "START"))

    val GB = EmuSystem(
        id = "gb",
        name = "Game Boy",
        shortName = "GB",
        extensions = listOf("gb", "dmg", "sgb"),
        buttons = gameBoyButtons,
        pad = gameBoyPad,
        defaultKeys = gameBoyKeys,
        aspect = 160f / 144f,
        recompiled = true,
    )
    val GBC = EmuSystem(
        id = "gbc",
        name = "Game Boy Color",
        shortName = "GBC",
        extensions = listOf("gbc", "cgb"),
        buttons = gameBoyButtons,
        pad = gameBoyPad,
        defaultKeys = gameBoyKeys,
        aspect = 160f / 144f,
        recompiled = true,
    )

    /** Super Nintendo : bits dans l'ordre de lecture de la manette (B, Y, Select, Start, haut, bas, gauche, droite, A, X, L, R). */
    val SNES = EmuSystem(
        id = "snes",
        name = "Super Nintendo",
        shortName = "SNES",
        extensions = listOf("sfc", "smc", "fig", "swc"),
        buttons = listOf(
            PadButton("B", "B", 0x001),
            PadButton("Y", "Y", 0x002),
            PadButton("SELECT", "SELECT", 0x004),
            PadButton("START", "START", 0x008),
            PadButton("UP", "↑", 0x010),
            PadButton("DOWN", "↓", 0x020),
            PadButton("LEFT", "←", 0x040),
            PadButton("RIGHT", "→", 0x080),
            PadButton("A", "A", 0x100),
            PadButton("X", "X", 0x200),
            PadButton("L", "L", 0x400),
            PadButton("R", "R", 0x800),
        ),
        // Losange : Y à gauche, B en bas, X en haut, A à droite.
        pad = PadLayout(face = listOf("Y", "B", "X", "A"), center = listOf("SELECT", "START"), shoulders = listOf("L", "R")),
        // Par position : le bouton du bas de la manette est B, celui de droite A…
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_A to "B",
            KeyEvent.KEYCODE_BUTTON_B to "A",
            KeyEvent.KEYCODE_BUTTON_X to "Y",
            KeyEvent.KEYCODE_BUTTON_Y to "X",
            KeyEvent.KEYCODE_BUTTON_L1 to "L",
            KeyEvent.KEYCODE_BUTTON_R1 to "R",
            KeyEvent.KEYCODE_BUTTON_START to "START",
            KeyEvent.KEYCODE_BUTTON_SELECT to "SELECT",
            KeyEvent.KEYCODE_DPAD_UP to "UP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
            KeyEvent.KEYCODE_Z to "B",
            KeyEvent.KEYCODE_X to "A",
            KeyEvent.KEYCODE_A to "Y",
            KeyEvent.KEYCODE_S to "X",
            KeyEvent.KEYCODE_Q to "L",
            KeyEvent.KEYCODE_W to "R",
            KeyEvent.KEYCODE_ENTER to "START",
            KeyEvent.KEYCODE_SHIFT_RIGHT to "SELECT",
        ),
        // Image de 256 × 224 montrée en 4:3, comme sur un téléviseur.
        aspect = 4f / 3f,
        recompiled = true,
    )

    /** Mega Drive : manette à trois boutons (bits de core/src/md/mod.rs). */
    val MD = EmuSystem(
        id = "md",
        name = "Mega Drive",
        shortName = "MD",
        extensions = listOf("md", "gen", "smd", "bin"),
        buttons = listOf(
            PadButton("A", "A", 0x01),
            PadButton("B", "B", 0x02),
            PadButton("C", "C", 0x04),
            PadButton("START", "START", 0x08),
            PadButton("UP", "↑", 0x10),
            PadButton("DOWN", "↓", 0x20),
            PadButton("LEFT", "←", 0x40),
            PadButton("RIGHT", "→", 0x80),
        ),
        pad = PadLayout(face = listOf("A", "B", "C"), center = listOf("START")),
        // Par position : X, A, B de la manette (rangée gauche, bas, droite) pour A, B, C.
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_X to "A",
            KeyEvent.KEYCODE_BUTTON_A to "B",
            KeyEvent.KEYCODE_BUTTON_B to "C",
            KeyEvent.KEYCODE_BUTTON_Y to "A",
            KeyEvent.KEYCODE_BUTTON_R1 to "C",
            KeyEvent.KEYCODE_BUTTON_START to "START",
            KeyEvent.KEYCODE_DPAD_UP to "UP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
            KeyEvent.KEYCODE_A to "A",
            KeyEvent.KEYCODE_Z to "A",
            KeyEvent.KEYCODE_S to "B",
            KeyEvent.KEYCODE_X to "B",
            KeyEvent.KEYCODE_D to "C",
            KeyEvent.KEYCODE_C to "C",
            KeyEvent.KEYCODE_ENTER to "START",
        ),
        // 320 × 224 (ou 256 × 224) montré en 4:3, comme sur un téléviseur.
        aspect = 4f / 3f,
        recompiled = true,
    )

    /** Master System (bits de core/src/sms/mod.rs) ; Pause est le bouton de la console. */
    val SMS = EmuSystem(
        id = "sms",
        name = "Master System",
        shortName = "SMS",
        extensions = listOf("sms"),
        buttons = listOf(
            PadButton("UP", "↑", 0x01),
            PadButton("DOWN", "↓", 0x02),
            PadButton("LEFT", "←", 0x04),
            PadButton("RIGHT", "→", 0x08),
            PadButton("B1", "1", 0x10),
            PadButton("B2", "2", 0x20),
            PadButton("PAUSE", "PAUSE", 0x40),
        ),
        pad = PadLayout(face = listOf("B1", "B2"), center = listOf("PAUSE")),
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_A to "B1",
            KeyEvent.KEYCODE_BUTTON_X to "B1",
            KeyEvent.KEYCODE_BUTTON_B to "B2",
            KeyEvent.KEYCODE_BUTTON_Y to "B2",
            KeyEvent.KEYCODE_BUTTON_START to "PAUSE",
            KeyEvent.KEYCODE_DPAD_UP to "UP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
            KeyEvent.KEYCODE_Z to "B1",
            KeyEvent.KEYCODE_X to "B2",
            KeyEvent.KEYCODE_ENTER to "PAUSE",
        ),
        aspect = 4f / 3f,
        recompiled = true,
    )

    /** Game Gear : boutons de la Master System, Start à la place de Pause. */
    val GG = EmuSystem(
        id = "gg",
        name = "Game Gear",
        shortName = "GG",
        extensions = listOf("gg"),
        buttons = SMS.buttons.map { if (it.id == "PAUSE") PadButton("PAUSE", "START", it.bit) else it },
        pad = SMS.pad,
        defaultKeys = SMS.defaultKeys,
        // Pixels plus larges que hauts (écran en 4:3).
        aspect = 4f / 3f,
        recompiled = true,
    )

    /** Amstrad GX4000 (bits de core/src/gx4000/mod.rs) : manette à deux boutons, PAUSE est le bouton de la console. */
    val GX4000 = EmuSystem(
        id = "gx4000",
        name = "Amstrad GX4000",
        shortName = "GX4000",
        extensions = listOf("cpr"),
        buttons = SMS.buttons,
        pad = SMS.pad,
        defaultKeys = SMS.defaultKeys,
        aspect = 4f / 3f,
        recompiled = true,
    )

    /** NES (bits dans l'ordre du registre de la manette, core/src/nes/mod.rs). */
    val NES = EmuSystem(
        id = "nes",
        name = "NES",
        shortName = "NES",
        extensions = listOf("nes"),
        buttons = listOf(
            PadButton("A", "A", 0x01),
            PadButton("B", "B", 0x02),
            PadButton("SELECT", "SELECT", 0x04),
            PadButton("START", "START", 0x08),
            PadButton("UP", "↑", 0x10),
            PadButton("DOWN", "↓", 0x20),
            PadButton("LEFT", "←", 0x40),
            PadButton("RIGHT", "→", 0x80),
        ),
        pad = PadLayout(face = listOf("B", "A"), center = listOf("SELECT", "START")),
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_A to "A",
            KeyEvent.KEYCODE_BUTTON_B to "B",
            KeyEvent.KEYCODE_BUTTON_X to "B",
            KeyEvent.KEYCODE_BUTTON_Y to "A",
            KeyEvent.KEYCODE_BUTTON_START to "START",
            KeyEvent.KEYCODE_BUTTON_SELECT to "SELECT",
            KeyEvent.KEYCODE_DPAD_UP to "UP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
            KeyEvent.KEYCODE_X to "A",
            KeyEvent.KEYCODE_Z to "B",
            KeyEvent.KEYCODE_ENTER to "START",
            KeyEvent.KEYCODE_SHIFT_RIGHT to "SELECT",
        ),
        aspect = 4f / 3f,
        recompiled = true,
    )

    /**
     * Nintendo 64 : boutons de la manette (bits 0-13, voir core/src/n64/bus.rs) ; la croix de la manette
     * virtuelle commande le stick analogique (bits 16-19).
     */
    val N64 = EmuSystem(
        id = "n64",
        name = "Nintendo 64",
        shortName = "N64",
        extensions = listOf("z64", "n64", "v64"),
        buttons = listOf(
            PadButton("A", "A", 1 shl 0),
            PadButton("B", "B", 1 shl 1),
            PadButton("Z", "Z", 1 shl 2),
            PadButton("START", "START", 1 shl 3),
            PadButton("DUP", "D↑", 1 shl 4),
            PadButton("DDOWN", "D↓", 1 shl 5),
            PadButton("DLEFT", "D←", 1 shl 6),
            PadButton("DRIGHT", "D→", 1 shl 7),
            PadButton("L", "L", 1 shl 8),
            PadButton("R", "R", 1 shl 9),
            PadButton("CU", "C↑", 1 shl 10),
            PadButton("CD", "C↓", 1 shl 11),
            PadButton("CL", "C←", 1 shl 12),
            PadButton("CR", "C→", 1 shl 13),
            PadButton("LEFT", "←", 1 shl 16),
            PadButton("RIGHT", "→", 1 shl 17),
            PadButton("UP", "↑", 1 shl 18),
            PadButton("DOWN", "↓", 1 shl 19),
        ),
        // Losange : B à gauche, A en bas, C↑ en haut, C→ à droite ; gâchettes Z, R, puis C←, C↓.
        pad = PadLayout(face = listOf("B", "A", "CU", "CR"), center = listOf("START"), shoulders = listOf("Z", "R", "CL", "CD")),
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_A to "A",
            KeyEvent.KEYCODE_BUTTON_X to "B",
            KeyEvent.KEYCODE_BUTTON_B to "CR",
            KeyEvent.KEYCODE_BUTTON_Y to "CU",
            KeyEvent.KEYCODE_BUTTON_L1 to "Z",
            KeyEvent.KEYCODE_BUTTON_L2 to "Z",
            KeyEvent.KEYCODE_BUTTON_R1 to "R",
            KeyEvent.KEYCODE_BUTTON_R2 to "R",
            KeyEvent.KEYCODE_BUTTON_SELECT to "L",
            KeyEvent.KEYCODE_BUTTON_START to "START",
            KeyEvent.KEYCODE_DPAD_UP to "UP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
            KeyEvent.KEYCODE_X to "A",
            KeyEvent.KEYCODE_Z to "B",
            KeyEvent.KEYCODE_A to "Z",
            KeyEvent.KEYCODE_S to "R",
            KeyEvent.KEYCODE_I to "CU",
            KeyEvent.KEYCODE_K to "CD",
            KeyEvent.KEYCODE_J to "CL",
            KeyEvent.KEYCODE_L to "CR",
            KeyEvent.KEYCODE_ENTER to "START",
        ),
        aspect = 4f / 3f,
        recompiled = true,
    )

    /**
     * Nintendo DS (bits de core/src/nds/mod.rs) : boutons 0-11, stylet 12 (position en 13-20 et 21-28,
     * voir [touchMask]). Image : écran du haut puis écran tactile.
     */
    val NDS = EmuSystem(
        id = "nds",
        name = "Nintendo DS",
        shortName = "NDS",
        extensions = listOf("nds"),
        buttons = listOf(
            PadButton("A", "A", 1 shl 0),
            PadButton("B", "B", 1 shl 1),
            PadButton("SELECT", "SELECT", 1 shl 2),
            PadButton("START", "START", 1 shl 3),
            PadButton("RIGHT", "→", 1 shl 4),
            PadButton("LEFT", "←", 1 shl 5),
            PadButton("UP", "↑", 1 shl 6),
            PadButton("DOWN", "↓", 1 shl 7),
            PadButton("R", "R", 1 shl 8),
            PadButton("L", "L", 1 shl 9),
            PadButton("X", "X", 1 shl 10),
            PadButton("Y", "Y", 1 shl 11),
        ),
        pad = PadLayout(face = listOf("Y", "B", "X", "A"), center = listOf("SELECT", "START"), shoulders = listOf("L", "R")),
        defaultKeys = SNES.defaultKeys,
        aspect = 256f / 384f,
        recompiled = true,
        touch = true,
    )

    /** Bits du doigt posé en ([x], [y]) de l'écran tactile (0 à 1). */
    fun touchMask(system: EmuSystem, x: Float, y: Float): Int = if (system.id == WIIU.id) {
        (1 shl 15) or ((x * 256).toInt().coerceIn(0, 255) shl 16) or ((y * 256).toInt().coerceIn(0, 255) shl 24)
    } else if (system.touchFull) {
        (1 shl 12) or ((x * 1024).toInt().coerceIn(0, 1023) shl 13) or ((y * 512).toInt().coerceIn(0, 511) shl 23)
    } else (1 shl 12) or ((x * 256).toInt().coerceIn(0, 255) shl 13) or ((y * 192).toInt().coerceIn(0, 191) shl 21)

    /** Manette de Sony, par position : croix en bas, rond à droite, carré à gauche, triangle en haut. */
    private val sonyKeys = mapOf(
        KeyEvent.KEYCODE_BUTTON_A to "CROSS",
        KeyEvent.KEYCODE_BUTTON_B to "CIRCLE",
        KeyEvent.KEYCODE_BUTTON_X to "SQUARE",
        KeyEvent.KEYCODE_BUTTON_Y to "TRIANGLE",
        KeyEvent.KEYCODE_BUTTON_L1 to "L1",
        KeyEvent.KEYCODE_BUTTON_R1 to "R1",
        KeyEvent.KEYCODE_BUTTON_L2 to "L2",
        KeyEvent.KEYCODE_BUTTON_R2 to "R2",
        KeyEvent.KEYCODE_BUTTON_THUMBL to "L3",
        KeyEvent.KEYCODE_BUTTON_THUMBR to "R3",
        KeyEvent.KEYCODE_BUTTON_START to "START",
        KeyEvent.KEYCODE_BUTTON_SELECT to "SELECT",
        KeyEvent.KEYCODE_DPAD_UP to "UP",
        KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
        KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
        KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
        KeyEvent.KEYCODE_Z to "CROSS",
        KeyEvent.KEYCODE_X to "CIRCLE",
        KeyEvent.KEYCODE_A to "SQUARE",
        KeyEvent.KEYCODE_S to "TRIANGLE",
        KeyEvent.KEYCODE_Q to "L1",
        KeyEvent.KEYCODE_W to "R1",
        KeyEvent.KEYCODE_ENTER to "START",
        KeyEvent.KEYCODE_SHIFT_RIGHT to "SELECT",
    )

    /** PlayStation (bits de core/src/psx/mod.rs). */
    val PSX = EmuSystem(
        id = "psx",
        name = "PlayStation",
        shortName = "PS1",
        extensions = listOf("chd", "cue", "m3u", "iso", "img", "bin", "exe", "psexe"),
        buttons = listOf(
            PadButton("SELECT", "SELECT", 1 shl 0),
            PadButton("L3", "L3", 1 shl 1),
            PadButton("R3", "R3", 1 shl 2),
            PadButton("START", "START", 1 shl 3),
            PadButton("UP", "↑", 1 shl 4),
            PadButton("RIGHT", "→", 1 shl 5),
            PadButton("DOWN", "↓", 1 shl 6),
            PadButton("LEFT", "←", 1 shl 7),
            PadButton("L2", "L2", 1 shl 8),
            PadButton("R2", "R2", 1 shl 9),
            PadButton("L1", "L1", 1 shl 10),
            PadButton("R1", "R1", 1 shl 11),
            PadButton("TRIANGLE", "△", 1 shl 12),
            PadButton("CIRCLE", "○", 1 shl 13),
            PadButton("CROSS", "✕", 1 shl 14),
            PadButton("SQUARE", "□", 1 shl 15),
        ),
        pad = PadLayout(face = listOf("SQUARE", "CROSS", "TRIANGLE", "CIRCLE"), center = listOf("SELECT", "START"), shoulders = listOf("L1", "R1", "L2", "R2")),
        defaultKeys = sonyKeys,
        aspect = 4f / 3f,
        recompiled = true,
        analog = true,
    )

    /** Arcade (bits de core/src/arcade) : un jeu est une archive .zip, reconnue à son contenu. */
    val ARCADE = EmuSystem(
        id = "arcade",
        name = "Arcade (Neo Geo…)",
        shortName = "ARC",
        extensions = emptyList(),
        buttons = listOf(
            PadButton("UP", "↑", 1 shl 0),
            PadButton("DOWN", "↓", 1 shl 1),
            PadButton("LEFT", "←", 1 shl 2),
            PadButton("RIGHT", "→", 1 shl 3),
            PadButton("A", "A", 1 shl 4),
            PadButton("B", "B", 1 shl 5),
            PadButton("C", "C", 1 shl 6),
            PadButton("D", "D", 1 shl 7),
            PadButton("START", "START", 1 shl 8),
            PadButton("COIN", "PIÈCE", 1 shl 9),
            PadButton("SERVICE", "SERVICE", 1 shl 10),
            PadButton("TEST", "TEST", 1 shl 11),
        ),
        pad = PadLayout(face = listOf("A", "B", "C", "D"), center = listOf("COIN", "START")),
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_A to "A",
            KeyEvent.KEYCODE_BUTTON_B to "B",
            KeyEvent.KEYCODE_BUTTON_X to "C",
            KeyEvent.KEYCODE_BUTTON_Y to "D",
            KeyEvent.KEYCODE_BUTTON_START to "START",
            KeyEvent.KEYCODE_BUTTON_SELECT to "COIN",
            KeyEvent.KEYCODE_DPAD_UP to "UP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
            KeyEvent.KEYCODE_Z to "A",
            KeyEvent.KEYCODE_X to "B",
            KeyEvent.KEYCODE_A to "C",
            KeyEvent.KEYCODE_S to "D",
            KeyEvent.KEYCODE_ENTER to "START",
            KeyEvent.KEYCODE_SHIFT_RIGHT to "COIN",
        ),
        aspect = 4f / 3f,
        recompiled = true,
    )

    /** PSP (bits de la console, core/src/psp). */
    val PSP = EmuSystem(
        id = "psp",
        name = "PSP",
        shortName = "PSP",
        extensions = listOf("iso", "cso", "chd", "pbp", "elf", "prx"),
        buttons = listOf(
            PadButton("SELECT", "SELECT", 0x1),
            PadButton("START", "START", 0x8),
            PadButton("UP", "↑", 0x10),
            PadButton("RIGHT", "→", 0x20),
            PadButton("DOWN", "↓", 0x40),
            PadButton("LEFT", "←", 0x80),
            PadButton("L1", "L", 0x100),
            PadButton("R1", "R", 0x200),
            PadButton("TRIANGLE", "△", 0x1000),
            PadButton("CIRCLE", "○", 0x2000),
            PadButton("CROSS", "✕", 0x4000),
            PadButton("SQUARE", "□", 0x8000),
        ),
        pad = PadLayout(face = listOf("SQUARE", "CROSS", "TRIANGLE", "CIRCLE"), center = listOf("SELECT", "START"), shoulders = listOf("L1", "R1")),
        defaultKeys = sonyKeys,
        aspect = 480f / 272f,
        recompiled = true,
        analog = true,
    )

    /** Xbox (bits de core/src/xbox) : la croix de la manette virtuelle commande le stick gauche. */
    val XBOX = EmuSystem(
        id = "xbox",
        name = "Xbox",
        shortName = "XBOX",
        extensions = listOf("iso", "xiso", "chd", "xbe"),
        buttons = listOf(
            PadButton("DUP", "D↑", 1 shl 0),
            PadButton("DDOWN", "D↓", 1 shl 1),
            PadButton("DLEFT", "D←", 1 shl 2),
            PadButton("DRIGHT", "D→", 1 shl 3),
            PadButton("START", "START", 1 shl 4),
            PadButton("BACK", "BACK", 1 shl 5),
            PadButton("L3", "L3", 1 shl 6),
            PadButton("R3", "R3", 1 shl 7),
            PadButton("A", "A", 1 shl 8),
            PadButton("B", "B", 1 shl 9),
            PadButton("X", "X", 1 shl 10),
            PadButton("Y", "Y", 1 shl 11),
            PadButton("BLACK", "NOIR", 1 shl 12),
            PadButton("WHITE", "BLANC", 1 shl 13),
            PadButton("LT", "LT", 1 shl 14),
            PadButton("RT", "RT", 1 shl 15),
            PadButton("UP", "↑", 1 shl 16),
            PadButton("DOWN", "↓", 1 shl 17),
            PadButton("LEFT", "←", 1 shl 18),
            PadButton("RIGHT", "→", 1 shl 19),
        ),
        pad = PadLayout(face = listOf("X", "A", "Y", "B"), center = listOf("BACK", "START"), shoulders = listOf("LT", "RT", "WHITE", "BLACK")),
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_A to "A",
            KeyEvent.KEYCODE_BUTTON_B to "B",
            KeyEvent.KEYCODE_BUTTON_X to "X",
            KeyEvent.KEYCODE_BUTTON_Y to "Y",
            KeyEvent.KEYCODE_BUTTON_L1 to "WHITE",
            KeyEvent.KEYCODE_BUTTON_R1 to "BLACK",
            KeyEvent.KEYCODE_BUTTON_L2 to "LT",
            KeyEvent.KEYCODE_BUTTON_R2 to "RT",
            KeyEvent.KEYCODE_BUTTON_THUMBL to "L3",
            KeyEvent.KEYCODE_BUTTON_THUMBR to "R3",
            KeyEvent.KEYCODE_BUTTON_START to "START",
            KeyEvent.KEYCODE_BUTTON_SELECT to "BACK",
            KeyEvent.KEYCODE_DPAD_UP to "DUP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DDOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "DLEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "DRIGHT",
            KeyEvent.KEYCODE_Z to "A",
            KeyEvent.KEYCODE_X to "B",
            KeyEvent.KEYCODE_A to "X",
            KeyEvent.KEYCODE_S to "Y",
            KeyEvent.KEYCODE_Q to "LT",
            KeyEvent.KEYCODE_W to "RT",
            KeyEvent.KEYCODE_ENTER to "START",
            KeyEvent.KEYCODE_SHIFT_RIGHT to "BACK",
        ),
        aspect = 4f / 3f,
        recompiled = true,
    )

    /** Game Boy Advance (bits du registre des touches, core/src/gba). */
    val GBA = EmuSystem(
        id = "gba",
        name = "Game Boy Advance",
        shortName = "GBA",
        extensions = listOf("gba", "agb"),
        buttons = gameBoyButtons + listOf(PadButton("R", "R", 0x100), PadButton("L", "L", 0x200)),
        pad = PadLayout(face = listOf("B", "A"), center = listOf("SELECT", "START"), shoulders = listOf("L", "R")),
        defaultKeys = gameBoyKeys + mapOf(
            KeyEvent.KEYCODE_BUTTON_L1 to "L",
            KeyEvent.KEYCODE_BUTTON_R1 to "R",
            KeyEvent.KEYCODE_A to "L",
            KeyEvent.KEYCODE_S to "R",
        ),
        aspect = 240f / 160f,
        recompiled = true,
    )

    /** Dreamcast (bits de core/src/dc). */
    val DC = EmuSystem(
        id = "dc",
        name = "Dreamcast",
        shortName = "DC",
        extensions = listOf("gdi", "chd", "cue", "elf"),
        buttons = listOf(
            PadButton("A", "A", 1 shl 0),
            PadButton("B", "B", 1 shl 1),
            PadButton("X", "X", 1 shl 2),
            PadButton("Y", "Y", 1 shl 3),
            PadButton("START", "START", 1 shl 4),
            PadButton("UP", "↑", 1 shl 5),
            PadButton("DOWN", "↓", 1 shl 6),
            PadButton("LEFT", "←", 1 shl 7),
            PadButton("RIGHT", "→", 1 shl 8),
            PadButton("L", "L", 1 shl 9),
            PadButton("R", "R", 1 shl 10),
        ),
        pad = PadLayout(face = listOf("X", "A", "Y", "B"), center = listOf("START"), shoulders = listOf("L", "R")),
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_A to "A",
            KeyEvent.KEYCODE_BUTTON_B to "B",
            KeyEvent.KEYCODE_BUTTON_X to "X",
            KeyEvent.KEYCODE_BUTTON_Y to "Y",
            KeyEvent.KEYCODE_BUTTON_L1 to "L",
            KeyEvent.KEYCODE_BUTTON_R1 to "R",
            KeyEvent.KEYCODE_BUTTON_L2 to "L",
            KeyEvent.KEYCODE_BUTTON_R2 to "R",
            KeyEvent.KEYCODE_BUTTON_START to "START",
            KeyEvent.KEYCODE_DPAD_UP to "UP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
            KeyEvent.KEYCODE_Z to "A",
            KeyEvent.KEYCODE_X to "B",
            KeyEvent.KEYCODE_A to "X",
            KeyEvent.KEYCODE_S to "Y",
            KeyEvent.KEYCODE_Q to "L",
            KeyEvent.KEYCODE_W to "R",
            KeyEvent.KEYCODE_ENTER to "START",
        ),
        aspect = 4f / 3f,
        recompiled = true,
        analog = true,
    )

    /** Saturn (bits de core/src/saturn) : A, B, C en bas, X, Y, Z en gâchettes du milieu. */
    val SATURN = EmuSystem(
        id = "saturn",
        name = "Saturn",
        shortName = "SAT",
        extensions = listOf("chd", "cue", "m3u", "iso"),
        buttons = listOf(
            PadButton("UP", "↑", 1 shl 0),
            PadButton("DOWN", "↓", 1 shl 1),
            PadButton("LEFT", "←", 1 shl 2),
            PadButton("RIGHT", "→", 1 shl 3),
            PadButton("START", "START", 1 shl 4),
            PadButton("A", "A", 1 shl 5),
            PadButton("B", "B", 1 shl 6),
            PadButton("C", "C", 1 shl 7),
            PadButton("X", "X", 1 shl 8),
            PadButton("Y", "Y", 1 shl 9),
            PadButton("Z", "Z", 1 shl 10),
            PadButton("L", "L", 1 shl 11),
            PadButton("R", "R", 1 shl 12),
        ),
        pad = PadLayout(face = listOf("A", "B", "C"), center = listOf("START"), shoulders = listOf("L", "R", "X", "Z", "Y")),
        // Par position : X, A, B de la manette pour A, B, C ; Y, L1, R1 pour Y, X, Z ; gâchettes pour L et R.
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_X to "A",
            KeyEvent.KEYCODE_BUTTON_A to "B",
            KeyEvent.KEYCODE_BUTTON_B to "C",
            KeyEvent.KEYCODE_BUTTON_Y to "Y",
            KeyEvent.KEYCODE_BUTTON_L1 to "X",
            KeyEvent.KEYCODE_BUTTON_R1 to "Z",
            KeyEvent.KEYCODE_BUTTON_L2 to "L",
            KeyEvent.KEYCODE_BUTTON_R2 to "R",
            KeyEvent.KEYCODE_BUTTON_START to "START",
            KeyEvent.KEYCODE_DPAD_UP to "UP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
            KeyEvent.KEYCODE_Z to "A",
            KeyEvent.KEYCODE_X to "B",
            KeyEvent.KEYCODE_C to "C",
            KeyEvent.KEYCODE_A to "X",
            KeyEvent.KEYCODE_S to "Y",
            KeyEvent.KEYCODE_D to "Z",
            KeyEvent.KEYCODE_Q to "L",
            KeyEvent.KEYCODE_W to "R",
            KeyEvent.KEYCODE_ENTER to "START",
        ),
        aspect = 4f / 3f,
        recompiled = true,
    )

    /**
     * GameCube (bits de core/src/gc/si.rs). La croix de la manette virtuelle pousse le stick gauche à fond
     * (octets signés, sans bit commun entre deux sens opposés) ; la croix de la console est à part.
     */
    val GC = EmuSystem(
        id = "gc",
        name = "GameCube",
        shortName = "GC",
        extensions = listOf("iso", "gcm", "rvz", "wia", "ciso", "chd", "dol", "elf"),
        buttons = listOf(
            PadButton("A", "A", 1),
            PadButton("B", "B", 2),
            PadButton("X", "X", 4),
            PadButton("Y", "Y", 8),
            PadButton("START", "START", 16),
            PadButton("DUP", "D↑", 32),
            PadButton("DDOWN", "D↓", 64),
            PadButton("DLEFT", "D←", 128),
            PadButton("DRIGHT", "D→", 256),
            PadButton("L", "L", 512),
            PadButton("R", "R", 1024),
            PadButton("Z", "Z", 2048),
            PadButton("CU", "C↑", 4096),
            PadButton("CD", "C↓", 8192),
            PadButton("CL", "C←", 16384),
            PadButton("CR", "C→", 32768),
            PadButton("RIGHT", "→", 0x7E shl 16),
            PadButton("LEFT", "←", 0x80 shl 16),
            PadButton("DOWN", "↓", 0x7E shl 24),
            PadButton("UP", "↑", 0x80 shl 24),
        ),
        pad = PadLayout(face = listOf("B", "A", "Y", "X"), center = listOf("START"), shoulders = listOf("L", "R", "Z")),
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_A to "A",
            KeyEvent.KEYCODE_BUTTON_X to "B",
            KeyEvent.KEYCODE_BUTTON_B to "X",
            KeyEvent.KEYCODE_BUTTON_Y to "Y",
            KeyEvent.KEYCODE_BUTTON_L1 to "Z",
            KeyEvent.KEYCODE_BUTTON_R1 to "Z",
            KeyEvent.KEYCODE_BUTTON_L2 to "L",
            KeyEvent.KEYCODE_BUTTON_R2 to "R",
            KeyEvent.KEYCODE_BUTTON_START to "START",
            KeyEvent.KEYCODE_DPAD_UP to "UP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
            KeyEvent.KEYCODE_X to "A",
            KeyEvent.KEYCODE_Z to "B",
            KeyEvent.KEYCODE_S to "X",
            KeyEvent.KEYCODE_A to "Y",
            KeyEvent.KEYCODE_Q to "L",
            KeyEvent.KEYCODE_W to "R",
            KeyEvent.KEYCODE_D to "Z",
            KeyEvent.KEYCODE_I to "CU",
            KeyEvent.KEYCODE_K to "CD",
            KeyEvent.KEYCODE_J to "CL",
            KeyEvent.KEYCODE_L to "CR",
            KeyEvent.KEYCODE_ENTER to "START",
        ),
        aspect = 4f / 3f,
        recompiled = true,
        analog = true,
    )

    /** Neo Geo Pocket et Neo Geo Pocket Color (bits de core/src/ngp). */
    val NGP = EmuSystem(
        id = "ngp",
        name = "Neo Geo Pocket",
        shortName = "NGP",
        extensions = listOf("ngp", "ngc", "npc"),
        buttons = listOf(
            PadButton("UP", "↑", 0x01),
            PadButton("DOWN", "↓", 0x02),
            PadButton("LEFT", "←", 0x04),
            PadButton("RIGHT", "→", 0x08),
            PadButton("A", "A", 0x10),
            PadButton("B", "B", 0x20),
            PadButton("OPTION", "OPTION", 0x40),
        ),
        pad = PadLayout(face = listOf("A", "B"), center = listOf("OPTION")),
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_A to "A",
            KeyEvent.KEYCODE_BUTTON_X to "A",
            KeyEvent.KEYCODE_BUTTON_B to "B",
            KeyEvent.KEYCODE_BUTTON_Y to "B",
            KeyEvent.KEYCODE_BUTTON_START to "OPTION",
            KeyEvent.KEYCODE_DPAD_UP to "UP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "LEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "RIGHT",
            KeyEvent.KEYCODE_Z to "A",
            KeyEvent.KEYCODE_X to "B",
            KeyEvent.KEYCODE_ENTER to "OPTION",
        ),
        aspect = 160f / 152f,
        recompiled = true,
    )

    /** PS Vita (bits de core/src/vita) : programmes libres ou déjà en clair. */
    val VITA = EmuSystem(
        id = "vita",
        name = "PS Vita",
        shortName = "VITA",
        extensions = listOf("vpk", "velf", "elf"),
        buttons = listOf(
            PadButton("SELECT", "SELECT", 1 shl 0),
            PadButton("START", "START", 1 shl 1),
            PadButton("UP", "↑", 1 shl 2),
            PadButton("RIGHT", "→", 1 shl 3),
            PadButton("DOWN", "↓", 1 shl 4),
            PadButton("LEFT", "←", 1 shl 5),
            PadButton("L1", "L", 1 shl 6),
            PadButton("R1", "R", 1 shl 7),
            PadButton("TRIANGLE", "△", 1 shl 8),
            PadButton("CIRCLE", "○", 1 shl 9),
            PadButton("CROSS", "✕", 1 shl 10),
            PadButton("SQUARE", "□", 1 shl 11),
        ),
        pad = PadLayout(face = listOf("SQUARE", "CROSS", "TRIANGLE", "CIRCLE"), center = listOf("SELECT", "START"), shoulders = listOf("L1", "R1")),
        defaultKeys = sonyKeys,
        aspect = 960f / 544f,
        recompiled = true,
        touch = true,
        touchFull = true,
    )

    /**
     * Wii U (bits de core/src/wiiu) : programmes libres ou déjà en clair. La croix de la manette virtuelle
     * pousse le stick gauche (quartets signés, sans bit commun entre deux sens opposés).
     */
    val WIIU = EmuSystem(
        id = "wiiu",
        name = "Wii U",
        shortName = "WIIU",
        extensions = listOf("rpx", "wuhb", "elf"),
        buttons = listOf(
            PadButton("A", "A", 1),
            PadButton("B", "B", 2),
            PadButton("X", "X", 4),
            PadButton("Y", "Y", 8),
            PadButton("PLUS", "+", 16),
            PadButton("MINUS", "−", 32),
            PadButton("DUP", "D↑", 64),
            PadButton("DDOWN", "D↓", 128),
            PadButton("DLEFT", "D←", 256),
            PadButton("DRIGHT", "D→", 512),
            PadButton("L", "L", 1024),
            PadButton("R", "R", 2048),
            PadButton("ZL", "ZL", 4096),
            PadButton("ZR", "ZR", 8192),
            PadButton("HOME", "HOME", 16384),
            PadButton("RIGHT", "→", 6 shl 16),
            PadButton("LEFT", "←", 9 shl 16),
            PadButton("DOWN", "↓", 6 shl 20),
            PadButton("UP", "↑", 9 shl 20),
        ),
        pad = PadLayout(face = listOf("Y", "B", "X", "A"), center = listOf("MINUS", "PLUS"), shoulders = listOf("L", "R", "ZL", "ZR")),
        defaultKeys = mapOf(
            KeyEvent.KEYCODE_BUTTON_A to "B",
            KeyEvent.KEYCODE_BUTTON_B to "A",
            KeyEvent.KEYCODE_BUTTON_X to "Y",
            KeyEvent.KEYCODE_BUTTON_Y to "X",
            KeyEvent.KEYCODE_BUTTON_L1 to "L",
            KeyEvent.KEYCODE_BUTTON_R1 to "R",
            KeyEvent.KEYCODE_BUTTON_L2 to "ZL",
            KeyEvent.KEYCODE_BUTTON_R2 to "ZR",
            KeyEvent.KEYCODE_BUTTON_START to "PLUS",
            KeyEvent.KEYCODE_BUTTON_SELECT to "MINUS",
            KeyEvent.KEYCODE_DPAD_UP to "DUP",
            KeyEvent.KEYCODE_DPAD_DOWN to "DDOWN",
            KeyEvent.KEYCODE_DPAD_LEFT to "DLEFT",
            KeyEvent.KEYCODE_DPAD_RIGHT to "DRIGHT",
            KeyEvent.KEYCODE_Z to "B",
            KeyEvent.KEYCODE_X to "A",
            KeyEvent.KEYCODE_A to "Y",
            KeyEvent.KEYCODE_S to "X",
            KeyEvent.KEYCODE_Q to "L",
            KeyEvent.KEYCODE_W to "R",
            KeyEvent.KEYCODE_ENTER to "PLUS",
            KeyEvent.KEYCODE_SHIFT_RIGHT to "MINUS",
        ),
        aspect = 1280f / 720f,
        recompiled = true,
        touch = true,
        touchFull = true,
    )

    val all: List<EmuSystem> = listOf(GB, GBC, SNES, MD, SMS, GG, NES, N64, NDS, PSX, ARCADE, PSP, XBOX, GBA, DC, SATURN, GC, NGP, VITA, WIIU, GX4000)

    fun byId(id: String): EmuSystem? = all.firstOrNull { it.id == id }

    /** Systèmes qui reconnaissent l'extension [ext]. */
    fun forExtension(ext: String): List<EmuSystem> = all.filter { ext.lowercase() in it.extensions }

    /** Extensions de tous les systèmes (recherche dans les archives .zip). */
    val extensions: Set<String> get() = all.flatMap { it.extensions }.toSet()
}
