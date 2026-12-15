package com.romcloud.emu

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Bundle
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.widget.FrameLayout
import android.widget.Toast
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Écran de jeu : image, son, manette virtuelle, manettes physiques ; menu sur Retour. */
class PlayActivity : Activity() {
    private lateinit var game: Game
    private lateinit var system: EmuSystem
    private lateinit var controllers: Controllers
    private lateinit var screen: GameScreen
    /** Nintendo 64 : image montrée par le processeur graphique (sinon [screen]). */
    private var gpu: GpuScreen? = null
    private var gview = 0L
    private lateinit var pad: VirtualPad
    private var handle = 0L
    private var thread: EmuThread? = null
    @Volatile private var padMask = 0
    /** Stylet (écran tactile) : bits à envoyer, et doigt qui le tient. */
    @Volatile private var penMask = 0
    private var penId = -1
    @Volatile private var paused = false
    /** Touche attendue pour le bouton (réglage de la manette). */
    private var capture: ((Int) -> Unit)? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val g = GameLibrary(this).byId(intent.getStringExtra(EXTRA_GAME) ?: "")
        val s = g?.system
        if (g == null || s == null) {
            finish()
            return
        }
        game = g
        system = s
        controllers = Controllers(this, system)
        VulkanDrivers.applyEnv(this)
        Native.setBiosDir(GameLibrary.biosDir(this).absolutePath)
        handle = Native.open(system.id, game.rom.absolutePath, game.dir.absolutePath, true)
        if (handle == 0L) {
            Toast.makeText(this, "Lancement impossible : ${Native.lastError()}", Toast.LENGTH_LONG).show()
            finish()
            return
        }
        if (threeD()) Native.setInternalScale(handle, scalePref())
        liveScale = scalePref()
        if (textureOptions()) Native.setTextureRelief(handle, reliefPref())
        if (textureOptions()) Native.setSmooth2d(handle, smooth2dPref())
        gview = if (threeD()) Native.gpuView(handle) else 0L
        Native.setFilter(handle, if (gview != 0L) 0 else nativeFilter(filterPref()))
        val size = Native.size(handle)
        screen = GameScreen(this, size ushr 16, size and 0xFFFF, system.aspect)
        screen.smooth = filterPref() != 0
        pad = VirtualPad(this, system) { padMask = it }
        pad.visibility = if (Controllers.gamepadConnected(this) || !prefs().getBoolean("pad_visible", true)) View.GONE else View.VISIBLE
        val root = FrameLayout(this)
        if (gview != 0L) {
            val g = GpuScreen(this, gview, system.aspect)
            g.filter = filterPref()
            g.onLayoutGame = { bottom -> pad.gameBottom = bottom }
            gpu = g
            root.addView(g, FrameLayout.LayoutParams(-1, -1))
        } else {
            screen.onLayoutGame = { bottom -> pad.gameBottom = bottom }
            root.addView(screen, FrameLayout.LayoutParams(-1, -1))
        }
        root.addView(pad, FrameLayout.LayoutParams(-1, -1))
        if (system.touch) {
            pad.pen = ::onPen
            // Manette virtuelle masquée : les gestes arrivent à l'image.
            screen.setOnTouchListener { _, e ->
                onPen(e)
                true
            }
        }
        setContentView(root)
        hideSystemBars()
        matchRefreshRate(Native.fpsMilli(handle) / 1000f)
    }

    /**
     * Écran réglé sur une fréquence multiple de celle du jeu (50 Hz en Europe → 100 Hz ; 60 Hz → 60 ou
     * 120 Hz) : sinon les images restent affichées tantôt deux, tantôt trois rafraîchissements (saccades
     * visibles même quand l'émulation est à l'heure).
     */
    private fun matchRefreshRate(fps: Float) {
        if (fps <= 0f) return
        val d = display ?: return
        val cur = d.mode
        val best = d.supportedModes
            .filter { it.physicalWidth == cur.physicalWidth && it.physicalHeight == cur.physicalHeight }
            .filter { m -> val k = m.refreshRate / fps; kotlin.math.abs(k - kotlin.math.round(k)) < 0.02f && k >= 0.98f }
            .maxByOrNull { it.refreshRate }
        android.util.Log.i("romcloud-emu", "jeu à %.2f Hz ; modes %s ; choisi %s".format(fps, d.supportedModes.joinToString { "%.1f".format(it.refreshRate) }, best?.refreshRate))
        if (best != null) {
            window.attributes = window.attributes.also { it.preferredDisplayModeId = best.modeId }
        }
    }

    private fun prefs() = getSharedPreferences("play", Context.MODE_PRIVATE)

    private fun hideSystemBars() {
        window.insetsController?.let {
            it.hide(WindowInsets.Type.systemBars())
            it.systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }
    }

    override fun onResume() {
        super.onResume()
        if (handle != 0L && thread == null) {
            thread = EmuThread().also { it.start() }
        }
    }

    override fun onPause() {
        super.onPause()
        stopThread()
        if (handle != 0L) Native.flush(handle)
    }

    override fun onDestroy() {
        super.onDestroy()
        stopThread()
        gpu?.release()
        if (gview != 0L) {
            Native.viewRelease(gview)
            gview = 0L
        }
        if (handle != 0L) {
            Native.close(handle)
            handle = 0L
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        hideSystemBars()
    }

    private fun stopThread() {
        thread?.let {
            it.running = false
            it.join(2000)
        }
        thread = null
    }

    // --- Manettes physiques ---

    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        capture?.let { assign ->
            if (event.action == KeyEvent.ACTION_DOWN && event.keyCode != KeyEvent.KEYCODE_BACK) {
                assign(event.keyCode)
                return true
            }
        }
        val fromController = event.source and (InputDevice.SOURCE_GAMEPAD or InputDevice.SOURCE_DPAD or InputDevice.SOURCE_KEYBOARD) != 0
        if (fromController && !paused && event.keyCode != KeyEvent.KEYCODE_BACK && controllers.onKey(event)) {
            if (event.action == KeyEvent.ACTION_DOWN && pad.visibility == View.VISIBLE && Controllers.isGamepad(event.device)) {
                pad.visibility = View.GONE // manette branchée : la manette virtuelle s'efface
            }
            return true
        }
        if (event.keyCode == KeyEvent.KEYCODE_BACK || event.keyCode == KeyEvent.KEYCODE_BUTTON_MODE) {
            if (event.action == KeyEvent.ACTION_UP) showMenu()
            return true
        }
        return super.dispatchKeyEvent(event)
    }

    override fun onGenericMotionEvent(event: MotionEvent): Boolean =
        (!paused && controllers.onMotion(event)) || super.onGenericMotionEvent(event)

    /**
     * Écran tactile : un doigt posé sur la moitié basse de l'image, hors des boutons, est le stylet
     * jusqu'à ce qu'il se lève. Rend ce doigt, ou -1.
     */
    private fun onPen(e: MotionEvent): Int {
        val r = screen.gameRect
        val top = if (system.touchFull) r.top else r.top + r.height() / 2
        val i = e.actionIndex
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> {
                val (x, y) = e.getX(i) to e.getY(i)
                val free = pad.visibility != View.VISIBLE || pad.hit(x, y) == 0
                if (penId == -1 && free && x >= r.left && x < r.right && y >= top && y < r.bottom) penId = e.getPointerId(i)
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> penId = -1
            MotionEvent.ACTION_POINTER_UP -> if (e.getPointerId(i) == penId) penId = -1
        }
        val p = if (penId == -1) -1 else e.findPointerIndex(penId)
        penMask = if (p < 0) 0 else Systems.touchMask(system, (e.getX(p) - r.left) / r.width(), (e.getY(p) - top) / (r.bottom - top))
        return penId
    }

    private fun buttons(): Int {
        if (paused) return 0
        val b = padMask or controllers.keyMask or controllers.axisMask
        // Doigt posé sur l'écran tactile : ses bits prennent la place de ceux des sticks.
        val pen = penMask
        return if (pen == 0) b else pen or (b and if (system.id == "wiiu") 0x7FFF else 0xFFF)
    }

    // --- Menu ---

    private fun showMenu() {
        paused = true
        pad.release()
        penMask = 0
        penId = -1
        controllers.releaseAll()
        val padShown = pad.visibility == View.VISIBLE
        val choices = filterChoices()
        val filter = choices[filterPref().coerceIn(choices.indices)]
        // Entrées du menu et leurs actions (celles de la 3D seulement pour les consoles dessinées par le processeur graphique).
        val entries = mutableListOf<Pair<String, () -> Unit>>(
            "Reprendre" to { paused = false },
            (if (padShown) "Masquer la manette virtuelle" else "Afficher la manette virtuelle") to {
                pad.visibility = if (padShown) View.GONE else View.VISIBLE
                prefs().edit().putBoolean("pad_visible", !padShown).apply()
                paused = false
            },
            "Configurer la manette" to { showMapping() },
            "Informations" to {
                AlertDialog.Builder(this).setTitle("Informations").setMessage(Native.stats(handle))
                    .setPositiveButton("OK") { _, _ -> paused = false }.setOnCancelListener { paused = false }.show()
            },
            "Lissage des pixels : $filter" to { showFilters() },
        )
        if (threeD()) {
            entries += "Résolution interne : ${SCALES_LABEL[SCALES.indexOf(scalePref()).coerceAtLeast(0)]}" to { showScales() }
            entries += "Baisser la résolution si le jeu ralentit : ${if (autoScalePref()) "oui" else "non"}" to {
                prefs().edit().putBoolean("autoscale_${system.id}", !autoScalePref()).apply()
                // Résolution choisie reprise (elle a pu être baissée depuis).
                Native.setInternalScale(handle, scalePref())
                liveScale = scalePref()
                paused = false
            }
        }
        if (textureOptions()) {
            entries += "Lissage des images 2D : ${SMOOTH_2D[smooth2dPref()]}" to {
                AlertDialog.Builder(this)
                    .setTitle("Lissage des images 2D")
                    .setSingleChoiceItems(SMOOTH_2D, smooth2dPref()) { d, which ->
                        prefs().edit().putInt("smooth2d_mode_${system.id}", which).apply()
                        Native.setSmooth2d(handle, which)
                        d.dismiss()
                        paused = false
                    }
                    .setOnCancelListener { paused = false }
                    .show()
            }
            entries += "Relief des textures (Sobel, lumières du jeu) : ${if (reliefPref()) "oui" else "non"}" to {
                val on = !reliefPref()
                prefs().edit().putBoolean("relief_${system.id}", on).apply()
                Native.setTextureRelief(handle, on)
                paused = false
            }
        }
        val discs = Native.discCount(handle)
        if (discs > 1) entries += "Changer de disque" to {
            AlertDialog.Builder(this)
                .setTitle("Changer de disque")
                .setItems(Array(discs) { "Disque ${it + 1}" }) { _, which ->
                    Native.setDisc(handle, which)
                    paused = false
                }
                .setOnCancelListener { paused = false }
                .show()
        }
        entries += "Quitter" to { finish() }
        AlertDialog.Builder(this)
            .setTitle(game.title)
            .setItems(entries.map { it.first }.toTypedArray()) { _, which -> entries[which].second() }
            .setOnCancelListener { paused = false }
            .show()
    }

    /** Filtres proposés : ceux de tous les systèmes, plus le rendu par plans si le système le permet. */
    private fun filterChoices(): Array<String> = when {
        threeD() -> FILTERS_3D
        system.id == "snes" -> FILTERS + LAYER_FILTERS
        else -> FILTERS
    }

    /**
     * Image en 3D dessinée par le processeur graphique : pas de Scale×N ni de xBRZ (faits pour les dessins en pixels ; sur de la
     * 3D ils déforment les textes et coûtaient une bonne part de chaque image). Choix : plus proche voisin,
     * bilinéaire (écran), ou plus proche voisin ×N (moteur) suivi du bilinéaire de l'écran.
     */
    private fun threeD() = system.id in GPU_SYSTEMS

    /** Retouches des textures (images 2D, relief) : propres à la Nintendo 64. */
    private fun textureOptions() = system.id == "n64"

    /** Lissage des images 2D gardé (images en 3D) : 0 aucun (par défaut), 1 bilinéaire, 2 xBRZ. */
    private fun smooth2dPref(): Int = prefs().getInt("smooth2d_mode_${system.id}", 0).coerceIn(0, 2)

    /** Relief des textures gardé (images en 3D), non par défaut. */
    private fun reliefPref(): Boolean = prefs().getBoolean("relief_${system.id}", false)

    /** Résolution interne gardée (images en 3D) : facteur 1, 2, 4, 6 ou 8. */
    private fun scalePref(): Int = prefs().getInt("scale_${system.id}", 1).takeIf { it in SCALES } ?: 1

    /** Résolution interne baissée d'un cran quand le jeu ne tient pas sa vitesse (non par défaut). */
    private fun autoScalePref(): Boolean = prefs().getBoolean("autoscale_${system.id}", false)

    /** Résolution interne en cours : celle choisie, ou moins si elle a été baissée (le choix reste gardé). */
    @Volatile private var liveScale = 1

    /** Dessin de la 3D k fois plus fin (bords et textures plus nets ; k² fois plus de pixels à dessiner). */
    private fun showScales() {
        val current = SCALES.indexOf(scalePref()).coerceAtLeast(0)
        AlertDialog.Builder(this)
            .setTitle("Résolution interne")
            .setSingleChoiceItems(SCALES_LABEL, current) { d, which ->
                prefs().edit().putInt("scale_${system.id}", SCALES[which]).apply()
                Native.setInternalScale(handle, SCALES[which])
                liveScale = SCALES[which]
                d.dismiss()
                paused = false
            }
            .setOnCancelListener { paused = false }
            .show()
    }

    /** Choix gardé (bilinéaire par défaut en 3D ; un ancien filtre hors liste devient bilinéaire). */
    private fun filterPref(): Int {
        val v = prefs().getInt("filter_${system.id}", if (threeD()) 1 else 0)
        return if (threeD()) (if (v >= FILTERS_3D.size) 1 else v) else v
    }

    /** Filtre du moteur pour un choix du menu. */
    private fun nativeFilter(choice: Int) = when {
        !threeD() -> choice
        // Plus proche voisin ×2 à ×6 : filtres 20 à 24 du moteur.
        choice >= 2 -> 18 + choice
        else -> 0
    }

    /** Agrandissement de l'image (Scale2x à Scale4x, xBRZ ×2 à ×6, par plans), gardé par système. */
    private fun showFilters() {
        val choices = filterChoices()
        val current = filterPref().coerceIn(choices.indices)
        AlertDialog.Builder(this)
            .setTitle("Lissage des pixels")
            .setSingleChoiceItems(choices, current) { d, which ->
                prefs().edit().putInt("filter_${system.id}", which).apply()
                gpu?.let { it.filter = which } ?: Native.setFilter(handle, nativeFilter(which))
                screen.smooth = which != 0
                d.dismiss()
                paused = false
            }
            .setOnCancelListener { paused = false }
            .show()
    }

    /** Boutons du système et leurs touches ; un bouton choisi attend la touche à lui associer. */
    private fun showMapping() {
        val items = system.buttons.map { b ->
            val keys = controllers.keysFor(b.id).joinToString(", ") { Controllers.keyName(it) }.ifEmpty { "—" }
            "${b.label} (${b.id}) : $keys"
        }.toTypedArray()
        AlertDialog.Builder(this)
            .setTitle("Manette — ${system.name}")
            .setItems(items) { _, which -> waitKey(system.buttons[which]) }
            .setNeutralButton("Par défaut") { _, _ ->
                controllers.reset()
                showMapping()
            }
            .setPositiveButton("Terminé") { _, _ -> paused = false }
            .setOnCancelListener { paused = false }
            .show()
    }

    private fun waitKey(button: PadButton) {
        val dialog = AlertDialog.Builder(this)
            .setTitle("${button.label} (${button.id})")
            .setMessage("Appuyez sur la touche de la manette ou du clavier à associer.")
            .setNeutralButton("Aucune touche") { _, _ ->
                controllers.clear(button.id)
                capture = null
                showMapping()
            }
            .setNegativeButton("Annuler") { _, _ ->
                capture = null
                showMapping()
            }
            .create()
        capture = { code ->
            controllers.assign(code, button.id)
            capture = null
            dialog.dismiss()
            showMapping()
        }
        dialog.setOnKeyListener { _, keyCode, event ->
            if (keyCode != KeyEvent.KEYCODE_BACK && event.action == KeyEvent.ACTION_DOWN) {
                capture?.invoke(keyCode)
                true
            } else {
                false
            }
        }
        dialog.show()
    }

    // --- Émulation ---

    private inner class EmuThread : Thread("emulation") {
        @Volatile var running = true

        override fun run() {
            // Priorité haute : garde l'émulation sur les cœurs rapides.
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY)
            val gpu = gpu
            var size = Native.size(handle)
            val rate = Native.sampleRate(handle)
            val audioBuf = ByteBuffer.allocateDirect(rate * 2 * 2 / 10).order(ByteOrder.nativeOrder())
            val shorts = ShortArray(audioBuf.capacity() / 2)
            val minBuf = AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_STEREO, AudioFormat.ENCODING_PCM_16BIT)
            val track = runCatching {
                AudioTrack.Builder()
                    .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME).setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build())
                    .setAudioFormat(AudioFormat.Builder().setSampleRate(rate).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_OUT_STEREO).build())
                    // Un quart de seconde de réserve : absorbe les à-coups (traduction de code nouveau).
                    .setBufferSizeInBytes(maxOf(minBuf * 4, rate / 4 * 4))
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
                    .build()
            }.getOrNull()
            track?.play()
            val fps = Native.fpsMilli(handle).takeIf { it > 0 }?.div(1000.0) ?: 60.0
            var fpsMilli = Native.fpsMilli(handle)
            var period = (1_000_000_000.0 / fps).toLong()
            var next = System.nanoTime()
            // Échantillons (stéréo) confiés au son, et perdus faute de place.
            var written = 0L
            var dropped = 0L
            // Avance du son visée : trois images ; l'émulation attend au-delà (horloge du son).
            val targetLead = (rate * 3 / fps).toLong()
            // Lecture lancée dès l'avance visée (par défaut : tampon plein, jamais atteint ici).
            if (track != null && android.os.Build.VERSION.SDK_INT >= 31) {
                runCatching { track.setStartThresholdInFrames(targetLead.toInt()) }
            }
            var statFrames = 0
            var statEmu = 0L
            var statMax = 0L
            var statShow = 0L
            // Charge de ce fil annoncée à Android (12 et plus), qui choisit la fréquence des cœurs d'après elle.
            val hint = if (android.os.Build.VERSION.SDK_INT >= 31) {
                runCatching {
                    getSystemService(android.os.PerformanceHintManager::class.java)?.createHintSession(intArrayOf(android.os.Process.myTid()), period)
                }.getOrNull()
            } else null
            // Résolution automatique : durée réelle de 100 images, fenêtres lentes de suite.
            var windowStart = System.nanoTime()
            var slowWindows = 0
            try {
                while (running) {
                    if (paused) {
                        sleep(20)
                        next = System.nanoTime()
                        statFrames = 0
                        statEmu = 0
                        statMax = 0
                        statShow = 0
                        windowStart = next
                        slowWindows = 0
                        continue
                    }
                    // Filtre changé : image d'une autre taille.
                    val now = Native.size(handle)
                    if (gpu == null && now != size) {
                        size = now
                        screen.resize(size ushr 16, size and 0xFFFF)
                    }
                    val t0 = System.nanoTime()
                    // L'image reste dans le code natif : copiée plus bas droit dans l'image affichée.
                    Native.runFrame(handle, buttons(), null)
                    val t1 = System.nanoTime()
                    // Son de l'image, puis image montrée quand ce son sera joué (images et son ensemble ;
                    // l'avance prise sur les images légères couvre les lourdes).
                    audioBuf.clear()
                    val n = Native.audio(handle, audioBuf)
                    if (n > 0 && track != null) {
                        audioBuf.asShortBuffer().get(shorts, 0, n)
                        val w = track.write(shorts, 0, n, AudioTrack.WRITE_NON_BLOCKING)
                        if (w >= 0) {
                            written += w / 2
                            dropped += (n - w) / 2
                        }
                    }
                    val lead = if (track != null) written - (track.playbackHeadPosition.toLong() and 0xFFFF_FFFFL) else 0L
                    val showAt = if (track != null) System.nanoTime() + lead.coerceAtLeast(0) * 1_000_000_000L / rate else next + period
                    // Image d'une autre taille que le tampon (changée pendant cette image) : pas montrée.
                    if (gpu != null) gpu.submit(showAt) else if (Native.size(handle) == size) screen.submit(handle, showAt)
                    // Mesure (journal) : durée de l'émulation et de l'affichage, tampon du son vidé.
                    statFrames++
                    statEmu += t1 - t0
                    statMax = maxOf(statMax, t1 - t0)
                    statShow += System.nanoTime() - t1
                    if (android.os.Build.VERSION.SDK_INT >= 31) hint?.reportActualWorkDuration((System.nanoTime() - t0).coerceAtLeast(1))
                    if (statFrames == 100) {
                        android.util.Log.i("romcloud-emu", "100 images : émulation %.1f ms (max %.1f), affichage %.1f ms, sous-alimentations du son %d, échantillons perdus %d".format(statEmu / 1e8, statMax / 1e6, statShow / 1e8, track?.underrunCount ?: -1, dropped))
                        statFrames = 0
                        statEmu = 0
                        statMax = 0
                        statShow = 0
                        val end = System.nanoTime()
                        // Cadence changée par le jeu (PS1 européen : 60 puis 50 Hz) : période et écran à revoir.
                        val live = Native.fpsMilli(handle)
                        if (live > 0 && live != fpsMilli) {
                            fpsMilli = live
                            period = 1_000_000_000_000L / live
                            windowStart = end
                            runOnUiThread { matchRefreshRate(live / 1000f) }
                            if (android.os.Build.VERSION.SDK_INT >= 31) hint?.updateTargetWorkDuration(period)
                        }
                        slowWindows = if (end - windowStart > 101 * period) slowWindows + 1 else 0
                        windowStart = end
                        // Trois fenêtres de suite : un à-coup (traduction, programmes graphiques) ne suffit pas.
                        if (slowWindows >= 3 && liveScale > 1 && threeD() && autoScalePref()) {
                            liveScale = SCALES.last { it < liveScale }
                            Native.setInternalScale(handle, liveScale)
                            slowWindows = 0
                            android.util.Log.i("romcloud-emu", "jeu trop lent : résolution interne ×$liveScale")
                        }
                    }
                    if (track != null) {
                        // Horloge du son : on attend que le son en réserve redescende à l'avance visée.
                        // Garde-fou : son arrêté (lecture pas encore lancée, appareil occupé) ; au plus
                        // deux périodes d'attente.
                        val limit = System.nanoTime() + 2 * period
                        while (running && !paused && System.nanoTime() < limit) {
                            val ahead = written - (track.playbackHeadPosition.toLong() and 0xFFFF_FFFFL)
                            if (ahead <= targetLead) break
                            val ms = ((ahead - targetLead) * 1000 / rate).coerceIn(1, 20)
                            sleep(ms)
                        }
                        continue
                    }
                    next += period
                    // Jusqu'à deux images d'avance sur l'horaire.
                    val wait = next - AHEAD * period - System.nanoTime()
                    if (wait > 0) {
                        sleep(wait / 1_000_000, (wait % 1_000_000).toInt())
                    } else if (wait < -200_000_000) {
                        next = System.nanoTime() // trop en retard : on repart de maintenant
                    }
                }
            } finally {
                if (android.os.Build.VERSION.SDK_INT >= 31) hint?.close()
                track?.run {
                    stop()
                    release()
                }
            }
        }
    }

    companion object {
        /** Images d'avance permises à l'émulation sur l'horaire. */
        const val AHEAD = 2
        const val EXTRA_GAME = "game"
        /** Résolutions internes proposées (facteurs) et leurs noms. */
        val SCALES = intArrayOf(1, 2, 4, 6, 8)
        /** Lissage des images 2D de la Nintendo 64 (textes, interface, fonds), par algorithme. */
        val SMOOTH_2D = arrayOf("Aucun (console)", "Bilinéaire", "xBRZ")
        val SCALES_LABEL = arrayOf("×1 (résolution de la console)", "×2", "×4", "×6", "×8")
        /** Consoles dessinées par le processeur graphique (résolution interne réglable). */
        private val GPU_SYSTEMS = setOf("n64", "dc", "gc", "psp", "psx", "xbox", "vita", "saturn", "wiiu")

        /** Images en 3D : indices 0 aucun, 1 bilinéaire (écran), 2 à 6 plus proche voisin ×2 à ×6 + bilinéaire. */
        val FILTERS_3D = arrayOf(
            "Aucun (plus proche voisin)", "Bilinéaire",
            "Plus proche voisin ×2 + bilinéaire", "Plus proche voisin ×3 + bilinéaire", "Plus proche voisin ×4 + bilinéaire",
            "Plus proche voisin ×5 + bilinéaire", "Plus proche voisin ×6 + bilinéaire",
        )
        val FILTERS = arrayOf("Aucun (plus proche voisin)", "Scale2x", "Scale3x", "Scale4x", "xBRZ ×2", "xBRZ ×3", "xBRZ ×4", "xBRZ ×5", "xBRZ ×6")
        /** xBRZ sur chaque plan (sprites et décors séparés), indices 9 à 13 du moteur. */
        val LAYER_FILTERS = arrayOf("xBRZ ×2 par plans", "xBRZ ×3 par plans", "xBRZ ×4 par plans", "xBRZ ×5 par plans", "xBRZ ×6 par plans")
    }
}

/** Image du jeu : en haut de l'écran en portrait (manette dessous), centrée en paysage ; pixels nets. */
class GameScreen(context: Context, w: Int, h: Int, private val aspect: Float) : View(context) {
    /**
     * Images en attente, chacune avec son heure d'affichage : l'émulation peut prendre un peu d'avance
     * (une image lourde suivie de légères, comme Zelda qui calcule une image sur trois) sans que
     * l'affichage en soit décalé. `front` : image affichée ; les suivantes dans l'ordre.
     */
    private var bitmaps = Array(SLOTS) { Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888) }
    private val showAt = LongArray(SLOTS)
    private var front = 0
    private var pending = 0
    private val lock = Object()
    private val paint = Paint().apply { isFilterBitmap = false }
    private val src = Rect(0, 0, w, h)
    private val baseHeight = h

    /** Nouvelle taille de l'image (filtre d'agrandissement changé). */
    fun resize(w: Int, h: Int) {
        synchronized(lock) {
            bitmaps = Array(SLOTS) { Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888) }
            pending = 0
            src.set(0, 0, w, h)
        }
    }

    /** Image agrandie par un filtre : lissée à la mise à l'échelle de l'écran ; sinon pixels nets. */
    var smooth: Boolean
        get() = paint.isFilterBitmap
        set(v) {
            paint.isFilterBitmap = v
            postInvalidate()
        }
    private val dst = RectF()
    /** Rectangle de l'image dans la vue. */
    val gameRect: RectF get() = dst
    var onLayoutGame: ((Float) -> Unit)? = null

    /** Nouvelle image (thread de l'émulation), à montrer à `at` (System.nanoTime) ; attend une place libre. */
    fun submit(handle: Long, at: Long) {
        synchronized(lock) {
            while (pending >= SLOTS - 1) {
                lock.wait(50)
                if (pending >= SLOTS - 1) pending-- // affichage arrêté (fenêtre cachée) : place reprise
            }
            val slot = (front + pending + 1) % SLOTS
            Native.blit(handle, bitmaps[slot])
            showAt[slot] = at
            pending++
        }
        postInvalidateOnAnimation()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        // Rapport d'aspect du système (Super Nintendo : 4:3), pixels nets.
        val ih = baseHeight.toFloat()
        val iw = ih * aspect
        val portrait = h > w
        val scale = if (portrait) w.toFloat() / iw else minOf(w.toFloat() / iw, h.toFloat() / ih)
        val dw = iw * scale
        val dh = ih * scale
        val left = (w - dw) / 2
        val top = if (portrait) h * 0.04f else (h - dh) / 2
        dst.set(left, top, left + dw, top + dh)
        onLayoutGame?.invoke(if (portrait) dst.bottom else 0f)
    }

    override fun onDraw(canvas: Canvas) {
        val now = System.nanoTime()
        var more: Boolean
        synchronized(lock) {
            // Dernière image dont l'heure est venue.
            while (pending > 0 && showAt[(front + 1) % SLOTS] <= now + HALF_REFRESH) {
                front = (front + 1) % SLOTS
                pending--
            }
            more = pending > 0
            lock.notifyAll()
            canvas.drawBitmap(bitmaps[front], src, dst, paint)
        }
        if (more) postInvalidateOnAnimation()
    }

    companion object {
        private const val SLOTS = 5
        /** Une image prévue dans moins d'une demi-période d'écran (120 Hz) part avec ce rafraîchissement. */
        private const val HALF_REFRESH = 4_000_000L
    }
}
