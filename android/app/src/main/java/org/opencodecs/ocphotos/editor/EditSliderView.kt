package org.opencodecs.ocphotos.editor

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import java.util.Locale
import kotlin.math.abs

/**
 * iPhone Photos-style slider for the edit toolbox: a thin ruler with
 * fine tick marks, a white vertical thumb and the numeric value
 * floating above it.  Dragging updates live; double-tapping resets to
 * the neutral/default value.  (The framework SeekBar draws Material
 * accents and a tall padded track, which does not match the iOS edit
 * screen.)
 */
class EditSliderView(context: Context) : View(context) {

    var min = -1f
    var max = 1f
    var defaultValue = 0f
    var step = 0f
    var formatter: (Float) -> String = { formatSigned(it) }
    var onValueChanged: ((Float) -> Unit)? = null
    var onValueCommitted: ((Float) -> Unit)? = null

    private var current = 0f
    private var dragging = false
    private var lastUpTime = 0L

    private val density = resources.displayMetrics.density
    private val thumbWidth = 4f * density
    private val thumbHeight = 28f * density
    private val rulerInset = 2f * density
    private val rulerBottom = 15f * density
    private val textSize = 15f * density

    private val tickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x59FFFFFF
        strokeWidth = 1.2f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val centerTickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xB3FFFFFF.toInt()
        strokeWidth = 1.6f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x33FFFFFF
        strokeWidth = 1.5f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val thumbPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = this@EditSliderView.textSize
        textAlign = Paint.Align.CENTER
        typeface = android.graphics.Typeface.DEFAULT_BOLD
    }
    private val thumbRect = RectF()

    /** Configures the range, default and value formatter, then resets to [value]. */
    fun configure(
        min: Float,
        max: Float,
        defaultValue: Float,
        value: Float = defaultValue,
        step: Float = 0f,
        formatter: (Float) -> String = { formatSigned(it) },
    ) {
        this.min = min
        this.max = max
        this.defaultValue = defaultValue
        this.step = step
        this.formatter = formatter
        this.current = value.coerceIn(min, max)
        invalidate()
    }

    fun setValue(value: Float, notify: Boolean = false) {
        val clamped = value.coerceIn(min, max)
        val changed = abs(clamped - current) > 1e-4f
        current = clamped
        invalidate()
        if (changed && notify) onValueChanged?.invoke(current)
    }

    fun getValue(): Float = current

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val desired = (textSize + 4f * density + thumbHeight + 10f * density).toInt() +
            paddingTop + paddingBottom
        setMeasuredDimension(w, resolveSize(desired, heightMeasureSpec))
    }

    private fun leftEdge(): Float = paddingLeft + rulerInset
    private fun rightEdge(): Float = width - paddingRight - rulerInset
    private fun rulerY(): Float = height - paddingBottom - rulerBottom

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val left = leftEdge()
        val right = rightEdge()
        val usable = (right - left).coerceAtLeast(1f)
        val ry = rulerY()
        val fraction = if (max > min) ((current - min) / (max - min)).coerceIn(0f, 1f) else 0f
        val thumbX = left + usable * fraction

        // Ruler line + tick marks (21 ticks, every fifth longer, centre bold).
        canvas.drawLine(left, ry, right, ry, trackPaint)
        val ticks = 20
        for (i in 0..ticks) {
            val tx = left + usable * i / ticks
            val centre = i == ticks / 2
            val major = i % 5 == 0
            val half = when {
                centre -> 6.5f * density
                major -> 5f * density
                else -> 3f * density
            }
            canvas.drawLine(tx, ry - half, tx, ry + half, if (centre) centerTickPaint else tickPaint)
        }

        // White rounded thumb.
        val halfH = thumbHeight / 2f
        thumbRect.set(thumbX - thumbWidth / 2f, ry - halfH, thumbX + thumbWidth / 2f, ry + halfH)
        canvas.drawRoundRect(thumbRect, thumbWidth / 2f, thumbWidth / 2f, thumbPaint)

        // Value readout floating above the thumb, kept inside the view.
        val text = formatter(current)
        val tw = textPaint.measureText(text)
        val minCx = paddingLeft + tw / 2f + 2f * density
        val maxCx = width - paddingRight - tw / 2f - 2f * density
        val cx = if (maxCx >= minCx) thumbX.coerceIn(minCx, maxCx) else width / 2f
        canvas.drawText(text, cx, paddingTop + textSize, textPaint)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!isEnabled) return false
        val left = leftEdge()
        val usable = (rightEdge() - left).coerceAtLeast(1f)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                dragging = true
                isPressed = true
                updateFromX(event.x, left, usable)
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (dragging) updateFromX(event.x, left, usable)
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                dragging = false
                isPressed = false
                if (event.actionMasked == MotionEvent.ACTION_UP) {
                    performClick()
                    val now = System.currentTimeMillis()
                    if (now - lastUpTime in 0..280L) {
                        // Double-tap resets to neutral, like tapping the value in Photos.
                        lastUpTime = 0L
                        setValue(defaultValue, notify = true)
                        onValueCommitted?.invoke(current)
                    } else {
                        lastUpTime = now
                        onValueCommitted?.invoke(current)
                    }
                }
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean = super.performClick()

    private fun updateFromX(x: Float, left: Float, usable: Float) {
        val fraction = ((x - left) / usable).coerceIn(0f, 1f)
        var v = min + (max - min) * fraction
        if (step > 0f) v = Math.round(v / step) * step
        setValue(v, notify = true)
    }

    companion object {
        private fun formatSigned(v: Float): String =
            String.format(Locale.US, "%+.2f", v)
    }
}
