package com.romcloud.emu

import android.content.Context
import android.hardware.input.InputManager
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent

/**
 * Manettes physiques et claviers : touche → bouton du système, réglable et gardé par système (préférences
 * « controllers », clé `keys_<système>`), touches par défaut du système sinon. Les croix analogiques
 * (axes HAT) et le stick gauche commandent la croix.
 */
class Controllers(private val context: Context, private val system: EmuSystem) {
    private val prefs = context.getSharedPreferences("controllers", Context.MODE_PRIVATE)
    private var keys: MutableMap<Int, String> = load()

    /** Boutons enfoncés au clavier ou aux boutons de la manette, et par les axes. */
    @Volatile var keyMask = 0
        private set
    @Volatile var axisMask = 0
        private set

    private fun load(): MutableMap<Int, String> {
        val saved = prefs.getString("keys_${system.id}", null) ?: return system.defaultKeys.toMutableMap()
        return saved.split(',').mapNotNull { part ->
            val (code, id) = part.split(':').takeIf { it.size == 2 } ?: return@mapNotNull null
            code.toIntOrNull()?.let { it to id }
        }.toMap().toMutableMap()
    }

    private fun save() {
        prefs.edit().putString("keys_${system.id}", keys.entries.joinToString(",") { "${it.key}:${it.value}" }).apply()
    }

    /** Touches associées au bouton [id]. */
    fun keysFor(id: String): List<Int> = keys.filterValues { it == id }.keys.toList()

    /** Associe la touche [keyCode] au bouton [id] (retirée de son ancien bouton). */
    fun assign(keyCode: Int, id: String) {
        keys[keyCode] = id
        save()
    }

    fun clear(id: String) {
        keys.entries.removeAll { it.value == id }
        save()
    }

    fun reset() {
        keys = system.defaultKeys.toMutableMap()
        prefs.edit().remove("keys_${system.id}").apply()
    }

    /** Touche d'une manette ou d'un clavier : vrai si elle commande un bouton du système. */
    fun onKey(event: KeyEvent): Boolean {
        val id = keys[event.keyCode] ?: return false
        val bit = system.button(id)?.bit ?: return false
        when (event.action) {
            KeyEvent.ACTION_DOWN -> keyMask = keyMask or bit
            KeyEvent.ACTION_UP -> keyMask = keyMask and bit.inv()
        }
        return true
    }

    /** Axes d'une manette : croix analogique (HAT) et stick gauche vers la croix. */
    fun onMotion(event: MotionEvent): Boolean {
        if (event.source and InputDevice.SOURCE_JOYSTICK != InputDevice.SOURCE_JOYSTICK) return false
        val sx = event.getAxisValue(MotionEvent.AXIS_X)
        val sy = event.getAxisValue(MotionEvent.AXIS_Y)
        // Stick analogique envoyé tel quel (zone morte de 12 %) ; sinon il commande la croix.
        val x = event.getAxisValue(MotionEvent.AXIS_HAT_X).takeIf { it != 0f || system.analog } ?: sx
        val y = event.getAxisValue(MotionEvent.AXIS_HAT_Y).takeIf { it != 0f || system.analog } ?: sy
        var m = 0
        if (system.analog && kotlin.math.hypot(sx, sy) > 0.12f) {
            val byte = { v: Float -> (v * 127).toInt().coerceIn(-127, 127) and 0xFF }
            m = (byte(sx) shl 16) or (byte(sy) shl 24)
        }
        val t = 0.5f
        if (x > t) m = m or (system.button("RIGHT")?.bit ?: 0)
        if (x < -t) m = m or (system.button("LEFT")?.bit ?: 0)
        if (y > t) m = m or (system.button("DOWN")?.bit ?: 0)
        if (y < -t) m = m or (system.button("UP")?.bit ?: 0)
        axisMask = m
        return true
    }

    fun releaseAll() {
        keyMask = 0
        axisMask = 0
    }

    companion object {
        /** Une manette de jeu est-elle branchée ? */
        fun gamepadConnected(context: Context): Boolean {
            val im = context.getSystemService(Context.INPUT_SERVICE) as InputManager
            return im.inputDeviceIds.any { id ->
                val d = im.getInputDevice(id) ?: return@any false
                isGamepad(d)
            }
        }

        /**
         * Manette externe : les capteurs du téléphone se déclarent parfois manette (le lecteur
         * d'empreintes « uinput-fpc » des Xiaomi : SOURCE_GAMEPAD), d'où la condition « externe ».
         */
        fun isGamepad(d: InputDevice?): Boolean {
            if (d == null || d.isVirtual) return false
            if (android.os.Build.VERSION.SDK_INT >= 29 && !d.isExternal) return false
            return d.sources and InputDevice.SOURCE_GAMEPAD == InputDevice.SOURCE_GAMEPAD ||
                d.sources and InputDevice.SOURCE_JOYSTICK == InputDevice.SOURCE_JOYSTICK
        }

        fun keyName(code: Int): String = KeyEvent.keyCodeToString(code).removePrefix("KEYCODE_").replace('_', ' ')
    }
}
