package com.romcloud.emu

import android.content.Context
import android.graphics.RectF
import android.os.Handler
import android.os.HandlerThread
import android.view.Choreographer
import android.view.SurfaceHolder
import android.view.SurfaceView

/**
 * Image du jeu montrée par le processeur graphique (Nintendo 64) : les images restent sur celui-ci (pas
 * de relecture ni de copie dans une Bitmap). Le fil de l'émulation range chaque image dans un
 * emplacement avec son heure ([submit]) ; un fil d'affichage, réglé sur l'écran (Choreographer), montre
 * la dernière dont l'heure est venue. Même mise en page que [GameScreen] (en haut en portrait, centrée
 * en paysage).
 */
class GpuScreen(context: Context, private val view: Long, private val aspect: Float) : SurfaceView(context), SurfaceHolder.Callback {
    private val showAt = LongArray(SLOTS)
    private var front = 0
    private var pending = 0
    /** Emplacement réservé par l'émulation (copie en cours), pas encore montrable. */
    private var reserved = false
    private val lock = Object()
    private val dst = RectF()
    @Volatile private var attached = false
    @Volatile private var dirty = true
    @Volatile private var running = true
    private var shown = -1
    /** Filtre : 0 plus proche voisin, 1 bilinéaire, k ≥ 2 plus proche voisin ×k + bilinéaire. */
    @Volatile var filter = 1
        set(v) {
            field = v
            dirty = true
        }
    var onLayoutGame: ((Float) -> Unit)? = null

    private val thread = HandlerThread("affichage", android.os.Process.THREAD_PRIORITY_DISPLAY).also { it.start() }
    private val handler = Handler(thread.looper)
    private val frameCallback = object : Choreographer.FrameCallback {
        override fun doFrame(frameTimeNanos: Long) {
            if (!running) return
            draw()
            Choreographer.getInstance().postFrameCallback(this)
        }
    }

    init {
        holder.addCallback(this)
        handler.post { Choreographer.getInstance().postFrameCallback(frameCallback) }
    }

    /** Dernière image du moteur rangée, à montrer à `at` (System.nanoTime) ; attend une place libre. */
    fun submit(at: Long) {
        val slot: Int
        synchronized(lock) {
            while (pending >= SLOTS - 2) {
                lock.wait(50)
                if (pending >= SLOTS - 2) pending-- // affichage arrêté (fenêtre cachée) : place reprise
            }
            slot = (front + pending + 1) % SLOTS
            reserved = true
        }
        Native.viewCapture(view, slot)
        synchronized(lock) {
            showAt[slot] = at
            pending++
            reserved = false
        }
    }

    private fun draw() {
        val slot: Int
        synchronized(lock) {
            val now = System.nanoTime()
            while (pending > 0 && showAt[(front + 1) % SLOTS] <= now + HALF_REFRESH) {
                front = (front + 1) % SLOTS
                pending--
            }
            slot = front
            lock.notifyAll()
        }
        if (!attached || (slot == shown && !dirty)) return
        dirty = false
        if (Native.viewShow(view, slot, filter, dst.left, dst.top, dst.width(), dst.height())) shown = slot else dirty = true
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        val iw = aspect
        val ih = 1f
        val portrait = h > w
        val scale = if (portrait) w / iw else minOf(w / iw, h / ih)
        val dw = iw * scale
        val dh = ih * scale
        val left = (w - dw) / 2
        val top = if (portrait) h * 0.04f else (h - dh) / 2
        dst.set(left, top, left + dw, top + dh)
        dirty = true
        onLayoutGame?.invoke(if (portrait) dst.bottom else 0f)
    }

    override fun surfaceCreated(holder: SurfaceHolder) {}

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        if (!attached) {
            attached = Native.viewAttach(view, holder.surface, width, height)
            if (!attached) android.util.Log.e("romcloud-emu", "affichage : ${Native.lastError()}")
        } else {
            Native.viewResize(view, width, height)
        }
        dirty = true
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        attached = false
        // Attend la fin d'un affichage en cours (verrou du moteur) avant que la surface disparaisse.
        Native.viewDetach(view)
    }

    /** Fil de l'affichage arrêté (fin du jeu). */
    fun release() {
        running = false
        thread.quitSafely()
        thread.join(500)
    }

    companion object {
        private const val SLOTS = 6
        /** Une image prévue dans moins d'une demi-période d'écran (120 Hz) part avec ce rafraîchissement. */
        private const val HALF_REFRESH = 4_000_000L
    }
}
