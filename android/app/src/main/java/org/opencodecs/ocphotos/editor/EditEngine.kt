package org.opencodecs.ocphotos.editor

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import kotlin.math.pow

/**
 * Renders the edit toolbox's tools onto bitmaps.
 *
 * Adjustments (exposure, brightness, contrast, saturation, warmth) and
 * filter presets compose into a single [ColorMatrix], applied once per
 * render; transforms (rotate, flip) use a canvas [Matrix].  Everything
 * runs on the caller's worker thread: bitmaps here can be tens of
 * megapixels, so nothing is allocated per pixel and no GPU or
 * RenderScript is required.
 */
object EditEngine {

    /**
     * The combined colour matrix for a set of tool values.  Tools at
     * their neutral value contribute nothing, so an untouched editor
     * is exactly the identity.
     */
    fun colorMatrixFor(values: Map<EditTool, Float>): ColorMatrix {
        val out = ColorMatrix()
        fun value(tool: EditTool) = values[tool] ?: tool.defaultValue

        val exposure = value(EditTool.EXPOSURE)
        if (!EditTool.EXPOSURE.isNeutral(exposure)) {
            val scale = 2.0.pow(exposure.toDouble()).toFloat()
            out.postConcat(ColorMatrix(floatArrayOf(
                scale, 0f, 0f, 0f, 0f,
                0f, scale, 0f, 0f, 0f,
                0f, 0f, scale, 0f, 0f,
                0f, 0f, 0f, 1f, 0f,
            )))
        }

        val brightness = value(EditTool.BRIGHTNESS) * 255f
        if (!EditTool.BRIGHTNESS.isNeutral(brightness / 255f)) {
            out.postConcat(ColorMatrix(floatArrayOf(
                1f, 0f, 0f, 0f, brightness,
                0f, 1f, 0f, 0f, brightness,
                0f, 0f, 1f, 0f, brightness,
                0f, 0f, 0f, 1f, 0f,
            )))
        }

        val contrast = value(EditTool.CONTRAST)
        if (!EditTool.CONTRAST.isNeutral(contrast)) {
            // scale around mid-grey (128)
            val scale = 1f + contrast
            val offset = 128f * (1f - scale)
            out.postConcat(ColorMatrix(floatArrayOf(
                scale, 0f, 0f, 0f, offset,
                0f, scale, 0f, 0f, offset,
                0f, 0f, scale, 0f, offset,
                0f, 0f, 0f, 1f, 0f,
            )))
        }

        val saturation = value(EditTool.SATURATION)
        if (!EditTool.SATURATION.isNeutral(saturation)) {
            out.postConcat(ColorMatrix().apply { setSaturation(saturation) })
        }

        val warmth = value(EditTool.WARMTH)
        if (!EditTool.WARMTH.isNeutral(warmth)) {
            val r = 1f + warmth
            val b = 1f - warmth
            out.postConcat(ColorMatrix(floatArrayOf(
                r, 0f, 0f, 0f, 0f,
                0f, 1f, 0f, 0f, 0f,
                0f, 0f, b, 0f, 0f,
                0f, 0f, 0f, 1f, 0f,
            )))
        }

        // Filter presets stack on top of the manual adjustments.
        when (value(EditTool.FILTER).toInt()) {
            1 -> out.postConcat(ColorMatrix().apply { setSaturation(0f) }) // Mono
            2 -> { // Sepia
                out.postConcat(ColorMatrix(floatArrayOf(
                    0.393f, 0.769f, 0.189f, 0f, 0f,
                    0.349f, 0.686f, 0.168f, 0f, 0f,
                    0.272f, 0.534f, 0.131f, 0f, 0f,
                    0f, 0f, 0f, 1f, 0f,
                )))
            }
            3 -> { // Vivid
                out.postConcat(ColorMatrix().apply { setSaturation(1.6f) })
            }
            4 -> { // Cool
                out.postConcat(ColorMatrix(floatArrayOf(
                    0.92f, 0f, 0f, 0f, 0f,
                    0f, 1f, 0f, 0f, 0f,
                    0f, 0f, 1.12f, 0f, 0f,
                    0f, 0f, 0f, 1f, 0f,
                )))
            }
        }
        return out
    }

    /** The geometric matrix for rotate/flip values. */
    fun geometryMatrixFor(values: Map<EditTool, Float>, width: Int, height: Int): Matrix {
        val m = Matrix()
        val quarterTurns = ((values[EditTool.ROTATE] ?: 0f).toInt() % 4 + 4) % 4
        if (quarterTurns != 0) {
            m.postRotate(quarterTurns * 90f, width / 2f, height / 2f)
        }
        when ((values[EditTool.FLIP] ?: 0f).toInt()) {
            1 -> m.postScale(-1f, 1f, width / 2f, height / 2f)
            2 -> m.postScale(1f, -1f, width / 2f, height / 2f)
        }
        return m
    }

    /**
     * Applies the toolbox values to [source] and returns a NEW bitmap
     * (the source is never modified, so the viewer keeps its original).
     * Returns null when out of memory.
     */
    fun render(source: Bitmap, values: Map<EditTool, Float>): Bitmap? {
        val geometry = geometryMatrixFor(values, source.width, source.height)
        val color = colorMatrixFor(values)

        // The transform may swap width/height (90-degree turns), so map
        // the source rect through the matrix for the output bounds.
        val srcRect = android.graphics.RectF(0f, 0f, source.width.toFloat(), source.height.toFloat())
        val dstRect = android.graphics.RectF()
        geometry.mapRect(dstRect, srcRect)
        val outW = dstRect.width().toInt().coerceAtLeast(1)
        val outH = dstRect.height().toInt().coerceAtLeast(1)
        geometry.postTranslate(-dstRect.left, -dstRect.top)

        return try {
            val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(out)
            val paint = Paint(Paint.FILTER_BITMAP_FLAG).apply {
                colorFilter = ColorMatrixColorFilter(color)
            }
            canvas.drawBitmap(source, geometry, paint)
            out
        } catch (_: OutOfMemoryError) {
            null
        } catch (_: IllegalArgumentException) {
            null
        }
    }

    /** True when every tool is at its neutral value (nothing to render). */
    fun isNeutral(values: Map<EditTool, Float>): Boolean =
        EditTool.values().all { it.isNeutral(values[it] ?: it.defaultValue) }

    /** Kept for the UI: the checkerboard-free black edit canvas colour. */
    val CANVAS_COLOR: Int = Color.BLACK
}
