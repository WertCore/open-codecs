package org.opencodecs.ocphotos.editor

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.View
import kotlin.math.min

/**
 * iPhone-Photos crop frame over the edit preview: a rule-of-thirds
 * grid with bright corner brackets, fitted to the displayed bitmap.
 * Purely visual (touch goes through to the zoomable preview beneath).
 */
class CropOverlayView(context: Context) : View(context) {

    private var imageWidth = 0
    private var imageHeight = 0
    private val density = resources.displayMetrics.density

    private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x66FFFFFF
        strokeWidth = 1f * density
        style = Paint.Style.STROKE
    }
    private val framePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        strokeWidth = 3f * density
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.SQUARE
    }

    fun setImageSize(w: Int, h: Int) {
        if (w == imageWidth && h == imageHeight) return
        imageWidth = w
        imageHeight = h
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (imageWidth <= 0 || imageHeight <= 0 || width == 0 || height == 0) return
        val scale = min(width.toFloat() / imageWidth, height.toFloat() / imageHeight)
        val rw = imageWidth * scale
        val rh = imageHeight * scale
        val left = (width - rw) / 2f
        val top = (height - rh) / 2f
        val right = left + rw
        val bottom = top + rh

        // Rule-of-thirds grid.
        for (i in 1..2) {
            val x = left + rw * i / 3f
            val y = top + rh * i / 3f
            canvas.drawLine(x, top, x, bottom, gridPaint)
            canvas.drawLine(left, y, right, y, gridPaint)
        }

        // Corner brackets.
        val arm = min(rw, rh) * 0.09f
        canvas.drawLine(left, top, left + arm, top, framePaint)
        canvas.drawLine(left, top, left, top + arm, framePaint)
        canvas.drawLine(right, top, right - arm, top, framePaint)
        canvas.drawLine(right, top, right, top + arm, framePaint)
        canvas.drawLine(left, bottom, left + arm, bottom, framePaint)
        canvas.drawLine(left, bottom, left, bottom - arm, framePaint)
        canvas.drawLine(right, bottom, right - arm, bottom, framePaint)
        canvas.drawLine(right, bottom, right, bottom - arm, framePaint)
    }
}
