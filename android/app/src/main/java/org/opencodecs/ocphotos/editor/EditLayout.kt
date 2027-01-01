package org.opencodecs.ocphotos.editor

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Where the pixels of a picture go when it is flipped, turned by [degrees] and made
 * larger by [cover] around its centre.  The result is the middle [outWidth] x
 * [outHeight] of [width] x [height].
 */
data class EditLayout(
    val width: Int,
    val height: Int,
    val outWidth: Int,
    val outHeight: Int,
    val degrees: Float,
    val cover: Float,
    private val flip: Boolean,
    private val sourceWidth: Int,
    private val sourceHeight: Int,
) {
    /**
     * Where a place (u, v) of the result was in the source, both from 0 to 1:
     * x = `[0]` u + `[1]` v + `[2]`, and y with the other three.
     */
    fun place(): FloatArray {
        val angle = Math.toRadians(degrees.toDouble())
        val (c, s) = cos(angle) / cover to sin(angle) / cover
        val mirror = if (flip) -1.0 else 1.0
        // From the centre of the result to that of the source.
        val left = (width - outWidth) / 2 - width / 2.0
        val top = (height - outHeight) / 2 - height / 2.0
        fun x(x: Double, y: Double) = mirror * (x * c + y * s) / sourceWidth
        fun y(x: Double, y: Double) = (y * c - x * s) / sourceHeight
        return doubleArrayOf(
            x(outWidth.toDouble(), 0.0), x(0.0, outHeight.toDouble()), x(left, top) + 0.5,
            y(outWidth.toDouble(), 0.0), y(0.0, outHeight.toDouble()), y(left, top) + 0.5,
        ).map { it.toFloat() }.toFloatArray()
    }

    companion object {
        fun of(state: EditState, sourceWidth: Int, sourceHeight: Int): EditLayout {
            val q = ((state.quarterTurns % 4) + 4) % 4
            val swap = q % 2 == 1
            val w0 = if (swap) sourceHeight else sourceWidth
            val h0 = if (swap) sourceWidth else sourceHeight
            val deg = state.straightenDeg.coerceIn(-45f, 45f)
            val rad = Math.toRadians(deg.toDouble())
            val c = abs(cos(rad)).toFloat()
            val s = abs(sin(rad)).toFloat()
            // Zoom to cover so a straightened photo has no empty corners.
            val cover = if (deg == 0f) 1f else max(
                (w0 * c + h0 * s) / w0,
                (w0 * s + h0 * c) / h0,
            )

            val aspect = state.aspect.ratio
            var outW = w0
            var outH = h0
            if (aspect != null) {
                if (w0.toFloat() / h0 > aspect) {
                    outW = (h0 * aspect).roundToInt().coerceIn(1, w0)
                } else {
                    outH = (w0 / aspect).roundToInt().coerceIn(1, h0)
                }
            }
            return EditLayout(w0, h0, outW, outH, q * 90f + deg, cover, state.flipHorizontal, sourceWidth, sourceHeight)
        }
    }
}
