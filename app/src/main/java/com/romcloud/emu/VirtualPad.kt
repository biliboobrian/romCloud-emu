package com.romcloud.emu

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.min

/**
 * Manette virtuelle, construite d'après la disposition du système ([PadLayout]) : croix à gauche,
 * boutons d'action à droite, boutons du milieu en bas, gâchettes en haut. Plusieurs doigts, glissement
 * d'un bouton à l'autre ; [onChange] reçoit le masque des boutons enfoncés.
 * En portrait, la manette occupe le bas de l'écran (sous l'image du jeu, voir [gameBottom]).
 */
class VirtualPad(context: Context, private val system: EmuSystem, private val onChange: (Int) -> Unit) : View(context) {
    /** Doigt du stylet (écran tactile) : ne commande pas de bouton. Reçoit aussi chaque geste. */
    var pen: ((MotionEvent) -> Int)? = null

    private class Zone(val id: String, val label: String, val bit: Int, val rect: RectF, val round: Boolean, val ink: Ink)

    /** Couleurs de la manette de la console. */
    private val theme = PadThemes.of(system)

    private fun ink(id: String, group: Ink) = theme.buttons[id] ?: group

    private val zones = mutableListOf<Zone>()
    private var dpadCenter = 0f to 0f
    private var dpadRadius = 0f
    private var mask = 0
    /** Bas de l'image du jeu (portrait) : la manette se place dessous. */
    var gameBottom = 0f
        set(v) {
            field = v
            layoutZones(width, height)
            invalidate()
        }

    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val symbol = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f
        color = Color.argb(150, 255, 255, 255)
    }
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) = layoutZones(w, h)

    private fun bit(id: String) = system.button(id)?.bit ?: 0
    private fun label(id: String) = system.button(id)?.label ?: id

    private fun layoutZones(w: Int, h: Int) {
        zones.clear()
        if (w == 0 || h == 0) return
        val portrait = h > w
        // Zone de la manette : sous l'image en portrait, tout l'écran en paysage.
        val top = if (portrait) gameBottom else 0f
        val areaH = h - top
        // En paysage, boutons un peu réduits si cela évite de recouvrir l'image.
        val side = (w - h * system.aspect) / 2
        val unit = if (portrait) min(w.toFloat(), areaH * 1.3f) / 9f else min(h / 9f, side / if (system.pad.face.size == 3) 4.9f else 4.2f).coerceAtLeast(h / if (system.pad.face.size == 3) 11f else 10f)
        text.textSize = unit * 0.42f
        // Croix.
        if (system.pad.dpad) {
            dpadRadius = unit * 1.55f
            dpadCenter = (unit * 0.6f + dpadRadius) to (top + areaH * if (portrait) 0.45f else 0.55f)
        }
        // Boutons d'action : en diagonale (deux), en ligne montante (trois), en losange (quatre), en ligne sinon.
        val face = system.pad.face
        val r = unit * 0.75f
        val fx = w - unit * 0.6f - dpadRadius
        val fy = dpadCenter.second
        val spots: List<Pair<Float, Float>> = when (face.size) {
            1 -> listOf(fx to fy)
            2 -> listOf((fx - unit * 0.95f) to (fy + unit * 0.45f), (fx + unit * 0.95f) to (fy - unit * 0.45f))
            3 -> (0..2).map { i -> (fx - unit * 0.35f + (i - 1) * unit * 1.6f) to (fy + (1 - i) * unit * 0.4f) }
            4 -> listOf((fx - unit * 1.2f) to fy, fx to (fy + unit * 1.2f), fx to (fy - unit * 1.2f), (fx + unit * 1.2f) to fy)
            else -> face.indices.map { i -> (fx + (i - (face.size - 1) / 2f) * unit * 1.7f) to fy }
        }
        face.forEachIndexed { i, id ->
            val (x, y) = spots[i]
            zones += Zone(id, label(id), bit(id), RectF(x - r, y - r, x + r, y + r), true, ink(id, theme.face))
        }
        // Boutons du milieu, en bas au centre.
        val cw = unit * 1.5f
        val ch = unit * 0.55f
        val cy = top + areaH - unit * (if (portrait) 0.9f else 0.7f)
        system.pad.center.forEachIndexed { i, id ->
            val cx = w / 2f + (i - (system.pad.center.size - 1) / 2f) * (cw + unit * 0.4f)
            zones += Zone(id, label(id), bit(id), RectF(cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2), false, ink(id, theme.center))
        }
        // Gâchettes, en haut de la zone de la manette.
        val sw = unit * 2.2f
        val sh = unit * 0.8f
        system.pad.shoulders.forEachIndexed { i, id ->
            val left = i % 2 == 0
            val x = if (left) unit * 0.4f else w - unit * 0.4f - sw
            val y = top + unit * 0.3f + (i / 2) * (sh + unit * 0.2f)
            zones += Zone(id, label(id), bit(id), RectF(x, y, x + sw, y + sh), false, ink(id, theme.shoulder))
        }
    }

    /** L'image du jeu passe-t-elle sous ce rectangle (paysage) ? */
    private fun overGame(r: RectF): Boolean {
        val side = (width - height * system.aspect) / 2
        return width > height && r.right > side && r.left < width - side
    }

    /** Fond d'un bouton : opaque à côté de l'image, translucide dessus ; enfoncé : éclairci. */
    private fun paint(color: Int, down: Boolean, over: Boolean): Paint {
        val lift = { v: Int -> if (down) v + (255 - v) * 45 / 100 else v }
        val alpha = if (over) (if (down) 230 else 150) else (if (down) 255 else 235)
        fill.color = Color.argb(alpha, lift(Color.red(color)), lift(Color.green(color)), lift(Color.blue(color)))
        return fill
    }

    override fun onDraw(canvas: Canvas) {
        if (system.pad.dpad) {
            val (cx, cy) = dpadCenter
            val arm = dpadRadius * 0.36f
            // Croix d'un seul tenant : deux barres arrondies, puis la direction enfoncée.
            val cross = android.graphics.Path().apply {
                addRoundRect(cx - dpadRadius, cy - arm, cx + dpadRadius, cy + arm, arm * 0.4f, arm * 0.4f, android.graphics.Path.Direction.CW)
                val v = android.graphics.Path()
                v.addRoundRect(cx - arm, cy - dpadRadius, cx + arm, cy + dpadRadius, arm * 0.4f, arm * 0.4f, android.graphics.Path.Direction.CW)
                op(v, android.graphics.Path.Op.UNION)
            }
            val over = overGame(RectF(cx - dpadRadius, cy - dpadRadius, cx + dpadRadius, cy + dpadRadius))
            canvas.drawPath(cross, paint(theme.dpad, false, over))
            canvas.drawPath(cross, stroke)
            for ((dir, dx, dy) in listOf(Triple("UP", 0, -1), Triple("DOWN", 0, 1), Triple("LEFT", -1, 0), Triple("RIGHT", 1, 0))) {
                val ex = cx + dx * dpadRadius
                val ey = cy + dy * dpadRadius
                val rect = RectF(min(cx, ex) - if (dx == 0) arm else 0f, min(cy, ey) - if (dy == 0) arm else 0f,
                    maxOf(cx, ex) + if (dx == 0) arm else 0f, maxOf(cy, ey) + if (dy == 0) arm else 0f)
                val b = bit(dir)
                if (b != 0 && mask and b == b) canvas.drawRoundRect(rect, arm * 0.4f, arm * 0.4f, paint(theme.dpad, true, over))
            }
        }
        for (z in zones) {
            val p = paint(z.ink.fill, mask and z.bit != 0, overGame(z.rect))
            text.color = z.ink.text
            if (z.round) {
                canvas.drawOval(z.rect, p)
                canvas.drawOval(z.rect, stroke)
            } else {
                val rr = z.rect.height() / 2
                canvas.drawRoundRect(z.rect, rr, rr, p)
                canvas.drawRoundRect(z.rect, rr, rr, stroke)
            }
            if (z.round && drawSymbol(canvas, z)) continue
            val size = text.textSize
            if (!z.round) text.textSize = size * 0.75f
            canvas.drawText(z.label, z.rect.centerX(), z.rect.centerY() + text.textSize * 0.35f, text)
            text.textSize = size
        }
    }

    /** Symboles de Sony, tracés (faux : bouton à inscription). */
    private fun drawSymbol(canvas: Canvas, z: Zone): Boolean {
        val (cx, cy) = z.rect.centerX() to z.rect.centerY()
        val r = z.rect.width() * 0.25f
        symbol.color = z.ink.text
        symbol.strokeWidth = z.rect.width() * 0.055f
        when (z.id) {
            "CIRCLE" -> canvas.drawCircle(cx, cy, r, symbol)
            "SQUARE" -> canvas.drawRect(cx - r * 0.85f, cy - r * 0.85f, cx + r * 0.85f, cy + r * 0.85f, symbol)
            "CROSS" -> {
                canvas.drawLine(cx - r * 0.85f, cy - r * 0.85f, cx + r * 0.85f, cy + r * 0.85f, symbol)
                canvas.drawLine(cx - r * 0.85f, cy + r * 0.85f, cx + r * 0.85f, cy - r * 0.85f, symbol)
            }
            "TRIANGLE" -> canvas.drawPath(android.graphics.Path().apply {
                moveTo(cx, cy - r * 1.1f)
                lineTo(cx + r, cy + r * 0.65f)
                lineTo(cx - r, cy + r * 0.65f)
                close()
            }, symbol)
            else -> return false
        }
        return true
    }

    /** Boutons sous le point (x, y). */
    fun hit(x: Float, y: Float): Int {
        var m = 0
        if (system.pad.dpad) {
            val dx = x - dpadCenter.first
            val dy = y - dpadCenter.second
            val d = hypot(dx, dy)
            if (d < dpadRadius * 1.35f && d > dpadRadius * 0.18f) {
                // Huit directions : secteurs de 45°.
                val angle = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble()))
                val sector = (((angle + 360 + 22.5) % 360) / 45).toInt()
                m = m or when (sector) {
                    0 -> bit("RIGHT")
                    1 -> bit("RIGHT") or bit("DOWN")
                    2 -> bit("DOWN")
                    3 -> bit("DOWN") or bit("LEFT")
                    4 -> bit("LEFT")
                    5 -> bit("LEFT") or bit("UP")
                    6 -> bit("UP")
                    else -> bit("UP") or bit("RIGHT")
                }
            }
        }
        for (z in zones) {
            val slack = if (z.round) z.rect.width() * 0.15f else z.rect.height() * 0.25f
            if (x >= z.rect.left - slack && x <= z.rect.right + slack && y >= z.rect.top - slack && y <= z.rect.bottom + slack) {
                if (z.round) {
                    val dx = abs(x - z.rect.centerX())
                    val dy = abs(y - z.rect.centerY())
                    if (hypot(dx, dy) > z.rect.width() / 2 + slack) continue
                }
                m = m or z.bit
            }
        }
        return m
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        var m = 0
        val penId = pen?.invoke(event) ?: -1
        val lifting = when (event.actionMasked) {
            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP -> event.actionIndex
            MotionEvent.ACTION_CANCEL -> -2
            else -> -1
        }
        if (lifting != -2) {
            for (i in 0 until event.pointerCount) {
                if (i != lifting && event.getPointerId(i) != penId) m = m or hit(event.getX(i), event.getY(i))
            }
        }
        if (m != mask) {
            if (m and mask.inv() != 0) performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
            mask = m
            onChange(m)
            invalidate()
        }
        return true
    }

    fun release() {
        if (mask != 0) {
            mask = 0
            onChange(0)
            invalidate()
        }
    }
}
