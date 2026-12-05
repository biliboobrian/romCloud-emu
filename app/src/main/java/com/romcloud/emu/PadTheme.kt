package com.romcloud.emu

/** Couleur d'un bouton : fond et inscription (null : blanche ou noire, selon la clarté du fond). */
data class Ink(val fill: Int, val label: Int? = null) {
    val text: Int get() = label ?: if (luminance(fill) > 0.55f) 0xFF1C1C20.toInt() else 0xFFFFFFFF.toInt()

    private fun luminance(c: Int) =
        (0.299f * (c shr 16 and 255) + 0.587f * (c shr 8 and 255) + 0.114f * (c and 255)) / 255f
}

/** Couleurs de la manette virtuelle d'une console : croix, boutons par identifiant, puis par groupe. */
data class PadTheme(
    val dpad: Int,
    val face: Ink,
    val center: Ink,
    val shoulder: Ink,
    val buttons: Map<String, Ink> = emptyMap(),
)

/**
 * Couleurs des vraies manettes. Versions européennes quand elles diffèrent : Super Nintendo à quatre
 * couleurs, Saturn noire.
 */
object PadThemes {
    private fun ink(fill: Long, label: Long? = null) = Ink(fill.toInt(), label?.toInt())

    private val BLACK = ink(0xFF2A2A2E)
    private val GRAY = ink(0xFF6E6E78)
    private val LIGHT = ink(0xFFC9C9CF)

    /** Symboles de Sony en couleur sur boutons sombres. */
    private val sony = mapOf(
        "TRIANGLE" to ink(0xFF2E2E34, 0xFF43C9A0),
        "CIRCLE" to ink(0xFF2E2E34, 0xFFF0566E),
        "CROSS" to ink(0xFF2E2E34, 0xFF86A8F0),
        "SQUARE" to ink(0xFF2E2E34, 0xFFE79AD0),
    )

    private val themes = mapOf(
        "gb" to PadTheme(0xFF26262B.toInt(), ink(0xFF8E1B52), ink(0xFF77747F), GRAY),
        "gbc" to PadTheme(0xFF26262B.toInt(), ink(0xFF34343C), ink(0xFF34343C), GRAY),
        "gba" to PadTheme(0xFFB4B1C6.toInt(), ink(0xFFB4B1C6), ink(0xFF8F8BA6), ink(0xFF9C98B4)),
        "nes" to PadTheme(0xFF1F1F22.toInt(), ink(0xFFC8102E), ink(0xFF2A2A2E), GRAY),
        "snes" to PadTheme(
            0xFF34343A.toInt(), GRAY, ink(0xFF4A4A52), LIGHT,
            mapOf("A" to ink(0xFFD4232B), "B" to ink(0xFFF2B40A), "X" to ink(0xFF2350B4), "Y" to ink(0xFF0E8C4B)),
        ),
        "n64" to PadTheme(
            0xFF8C8C94.toInt(), GRAY, ink(0xFFD3202A), ink(0xFF8C8C94),
            mapOf(
                "A" to ink(0xFF1E5BC6), "B" to ink(0xFF17964A), "START" to ink(0xFFD3202A), "Z" to ink(0xFF55555E),
                "CU" to ink(0xFFF2C500), "CD" to ink(0xFFF2C500), "CL" to ink(0xFFF2C500), "CR" to ink(0xFFF2C500),
            ),
        ),
        "gc" to PadTheme(
            0xFFB9B9C0.toInt(), LIGHT, ink(0xFFA7A7AF), ink(0xFFA7A7AF),
            mapOf(
                "A" to ink(0xFF14A596), "B" to ink(0xFFC4242E), "X" to LIGHT, "Y" to LIGHT, "Z" to ink(0xFF5B3FA8),
                "CU" to ink(0xFFF2C21A), "CD" to ink(0xFFF2C21A), "CL" to ink(0xFFF2C21A), "CR" to ink(0xFFF2C21A),
            ),
        ),
        "wiiu" to PadTheme(0xFF2A2A2E.toInt(), BLACK, ink(0xFF44444C), ink(0xFF2A2A2E)),
        "nds" to PadTheme(0xFFC4C6CC.toInt(), LIGHT, ink(0xFFA9ABB3), ink(0xFFB4B6BD)),
        "md" to PadTheme(0xFF26262A.toInt(), ink(0xFF303036), ink(0xFF6B7080), GRAY),
        "sms" to PadTheme(0xFF26262A.toInt(), ink(0xFF26262A), ink(0xFF55555E), GRAY),
        "gg" to PadTheme(0xFF2C2C32.toInt(), ink(0xFF3A3A42), ink(0xFF3A3A42), GRAY),
        "gx4000" to PadTheme(0xFF2E2E33.toInt(), ink(0xFF3C3C44), ink(0xFF5A5A63), GRAY),
        "saturn" to PadTheme(
            0xFF2A2A2E.toInt(), ink(0xFF3A3A40), ink(0xFF55555E), ink(0xFF2A2A2E),
            mapOf("X" to ink(0xFF55555E), "Y" to ink(0xFF55555E), "Z" to ink(0xFF55555E)),
        ),
        "dc" to PadTheme(
            0xFF8E9098.toInt(), LIGHT, ink(0xFFA7A9B0), ink(0xFFA7A9B0),
            mapOf("A" to ink(0xFFD8312B), "B" to ink(0xFF2560B8), "X" to ink(0xFFF0B41C), "Y" to ink(0xFF3E9B47)),
        ),
        "psx" to PadTheme(0xFF44444C.toInt(), ink(0xFF2E2E34), ink(0xFF44444C), ink(0xFF55555E), sony),
        "psp" to PadTheme(0xFF2E2E34.toInt(), ink(0xFF2E2E34), ink(0xFF3A3A42), ink(0xFF4A4A52), sony),
        "vita" to PadTheme(0xFF2E2E34.toInt(), ink(0xFF2E2E34), ink(0xFF3A3A42), ink(0xFF4A4A52), sony),
        "xbox" to PadTheme(
            0xFF3A3A40.toInt(), GRAY, ink(0xFF55555E), ink(0xFF44444C),
            mapOf(
                "A" to ink(0xFF4FA83A), "B" to ink(0xFFD03A30), "X" to ink(0xFF2F63C7), "Y" to ink(0xFFE8B21E),
                "BLACK" to ink(0xFF141416), "WHITE" to ink(0xFFEDEDF0),
            ),
        ),
        // Neo Geo : rouge, jaune, vert, bleu.
        "arcade" to PadTheme(
            0xFF26262A.toInt(), GRAY, ink(0xFF6E6E78), GRAY,
            mapOf("A" to ink(0xFFD8232B), "B" to ink(0xFFF2B90A), "C" to ink(0xFF1E9A4A), "D" to ink(0xFF2358C0), "COIN" to ink(0xFFB98A1E)),
        ),
        "ngp" to PadTheme(0xFF26262A.toInt(), ink(0xFF3A3A44), ink(0xFF55555E), GRAY),
    )

    private val default = PadTheme(0xFF44444C.toInt(), GRAY, GRAY, GRAY)

    fun of(system: EmuSystem): PadTheme = themes[system.id] ?: default

    /** Systèmes sans couleurs propres (essais). */
    fun missing(): List<String> = Systems.all.map { it.id }.filter { it !in themes }
}
