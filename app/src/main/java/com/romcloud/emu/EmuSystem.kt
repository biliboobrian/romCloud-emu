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

    val all: List<EmuSystem> = listOf(GB, GBC, SNES, MD)

    fun byId(id: String): EmuSystem? = all.firstOrNull { it.id == id }

    /** Systèmes qui reconnaissent l'extension [ext]. */
    fun forExtension(ext: String): List<EmuSystem> = all.filter { ext.lowercase() in it.extensions }

    /** Extensions de tous les systèmes (recherche dans les archives .zip). */
    val extensions: Set<String> get() = all.flatMap { it.extensions }.toSet()
}
