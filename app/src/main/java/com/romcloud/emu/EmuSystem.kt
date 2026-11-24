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
    )

    val all: List<EmuSystem> = listOf(GB, GBC)

    fun byId(id: String): EmuSystem? = all.firstOrNull { it.id == id }

    /** Systèmes qui reconnaissent l'extension [ext]. */
    fun forExtension(ext: String): List<EmuSystem> = all.filter { ext.lowercase() in it.extensions }

    /** Extensions de tous les systèmes (recherche dans les archives .zip). */
    val extensions: Set<String> get() = all.flatMap { it.extensions }.toSet()
}
