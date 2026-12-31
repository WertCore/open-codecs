package org.opencodecs.ocphotos.editor

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Renders the edit toolbox's state to a NEW bitmap (the source is never
 * modified).
 *
 *  - Colour: one pass over an ARGB int array with the Adjust parameters
 *    (exposure, brilliance, highlights, shadows, contrast, brightness,
 *    black point, saturation, vibrance, warmth, tint, sharpness,
 *    vignette) and the selected filter preset blended by its strength.
 *    Sharpness is a 3x3 unsharp pass on top when active.
 *  - Geometry: rotate / flip / straighten / aspect crop through a
 *    [Matrix] on a [Canvas]; straighten zooms to cover so no empty
 *    corners show, like Photos.
 *
 * Framework-only: no RenderScript, no GPU shader, no dependency.
 * [cancelled] is polled between row blocks so a superseded preview
 * stops early instead of wasting time.
 */
object EditEngine {

    /** Renders [state] over [source]; null when the state is neutral or OOM. */
    fun render(source: Bitmap, state: EditState, cancelled: () -> Boolean = { false }): Bitmap? {
        val colorActive = state.hasColorWork
        val geometryActive = state.hasGeometryWork
        if (!colorActive && !geometryActive) return null
        val colored: Bitmap = if (colorActive) {
            colorPass(source, state, cancelled) ?: return null
        } else {
            source
        }
        if (!geometryActive) return colored
        if (cancelled()) {
            if (colored !== source) colored.recycle()
            return null
        }
        val out = geometryPass(colored, state)
        if (colored !== source) colored.recycle()
        return out
    }

    // ------------------------------------------------------------------
    // Colour pass

    private fun colorPass(src: Bitmap, state: EditState, cancelled: () -> Boolean): Bitmap? {
        val w = src.width
        val h = src.height
        val total = w * h
        return try {
            val pixels = IntArray(total)
            src.getPixels(pixels, 0, w, 0, 0, w, h)
            val out = IntArray(total)

            val exposure = state.adjustment(Adjustment.EXPOSURE)
            val expScale = 2f.pow(exposure)
            val brilliance = state.adjustment(Adjustment.BRILLIANCE)
            val highlights = state.adjustment(Adjustment.HIGHLIGHTS)
            val shadows = state.adjustment(Adjustment.SHADOWS)
            val contrast = state.adjustment(Adjustment.CONTRAST)
            val brightness = state.adjustment(Adjustment.BRIGHTNESS)
            val blackPoint = state.adjustment(Adjustment.BLACK_POINT)
            val saturation = state.adjustment(Adjustment.SATURATION)
            val vibrance = state.adjustment(Adjustment.VIBRANCE)
            val warmth = state.adjustment(Adjustment.WARMTH)
            val tint = state.adjustment(Adjustment.TINT)
            val sharpness = state.adjustment(Adjustment.SHARPNESS)
            val vignette = state.adjustment(Adjustment.VIGNETTE)
            val filter = state.filter
            val filterAmount = if (filter == PhotoFilter.ORIGINAL) 0f
            else state.filterIntensity.coerceIn(0f, 1f)

            val brightDelta = brightness * 0.22f
            val contrastFactor = 1f + contrast * 0.7f
            val warmthR = 1f + warmth * 0.22f
            val warmthB = 1f - warmth * 0.22f
            val tintG = 1f - tint * 0.16f
            val tintRB = 1f + tint * 0.05f
            val blackLevel = blackPoint * 0.22f
            val blackInv = if (blackLevel > 0f) 1f / (1f - blackLevel) else 0f
            val blackLift = if (blackLevel < 0f) -blackLevel else 0f
            val satFactor = 1f + saturation
            val vigAmount = vignette * 0.65f

            val invW = 1f / w
            val invH = 1f / h

            for (y in 0 until h) {
                if ((y and 31) == 0 && cancelled()) return null
                val dy = (y + 0.5f) * invH - 0.5f
                val dy2 = dy * dy
                val row = y * w
                for (x in 0 until w) {
                    val p = pixels[row + x]
                    val a = p and -0x1000000
                    var r = ((p shr 16) and 0xFF) * INV255
                    var g = ((p shr 8) and 0xFF) * INV255
                    var b = (p and 0xFF) * INV255

                    // Exposure (stops) + brightness offset.
                    if (expScale != 1f || brightDelta != 0f) {
                        r = clamp01(r * expScale + brightDelta)
                        g = clamp01(g * expScale + brightDelta)
                        b = clamp01(b * expScale + brightDelta)
                    }

                    // Brilliance: lift shadows and add midtone contrast.
                    if (brilliance != 0f) {
                        val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                        val d = 1f - luma
                        val lift = brilliance * 0.16f * d * d
                        val cf = 1f + brilliance * 0.14f
                        r = clamp01((r + lift - 0.5f) * cf + 0.5f)
                        g = clamp01((g + lift - 0.5f) * cf + 0.5f)
                        b = clamp01((b + lift - 0.5f) * cf + 0.5f)
                    }

                    // Highlights: scale the upper luminance range.
                    if (highlights != 0f) {
                        val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                        val f = 1f + highlights * 0.45f * luma * luma
                        r = clamp01(r * f)
                        g = clamp01(g * f)
                        b = clamp01(b * f)
                    }

                    // Shadows: lift/crush the lower luminance range.
                    if (shadows != 0f) {
                        val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                        val d = 1f - luma
                        val add = shadows * 0.28f * d * d
                        r = clamp01(r + add)
                        g = clamp01(g + add)
                        b = clamp01(b + add)
                    }

                    // Black point: positive stretches blacks, negative mats them.
                    if (blackLevel > 0f) {
                        r = clamp01((r - blackLevel) * blackInv)
                        g = clamp01((g - blackLevel) * blackInv)
                        b = clamp01((b - blackLevel) * blackInv)
                    } else if (blackLevel < 0f) {
                        val keep = 1f - blackLift
                        r = clamp01(blackLift + r * keep)
                        g = clamp01(blackLift + g * keep)
                        b = clamp01(blackLift + b * keep)
                    }

                    // Contrast around mid-grey.
                    if (contrast != 0f) {
                        r = clamp01((r - 0.5f) * contrastFactor + 0.5f)
                        g = clamp01((g - 0.5f) * contrastFactor + 0.5f)
                        b = clamp01((b - 0.5f) * contrastFactor + 0.5f)
                    }

                    // Saturation.
                    if (saturation != 0f) {
                        val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                        r = clamp01(luma + (r - luma) * satFactor)
                        g = clamp01(luma + (g - luma) * satFactor)
                        b = clamp01(luma + (b - luma) * satFactor)
                    }

                    // Vibrance: boost muted colours more than saturated ones.
                    if (vibrance != 0f) {
                        val mx = max(r, max(g, b))
                        val mn = min(r, min(g, b))
                        val vf = 1f + vibrance * (1f - (mx - mn)) * 1.1f
                        val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                        r = clamp01(luma + (r - luma) * vf)
                        g = clamp01(luma + (g - luma) * vf)
                        b = clamp01(luma + (b - luma) * vf)
                    }

                    // Warmth (temperature) and tint (green/magenta).
                    if (warmth != 0f) {
                        r = clamp01(r * warmthR)
                        b = clamp01(b * warmthB)
                    }
                    if (tint != 0f) {
                        g = clamp01(g * tintG)
                        r = clamp01(r * tintRB)
                        b = clamp01(b * tintRB)
                    }

                    // Filter preset blended by strength.
                    if (filterAmount > 0f) {
                        var fr = r
                        var fg = g
                        var fb = b
                        when (filter) {
                            PhotoFilter.VIBRANT -> {
                                val luma = 0.2126f * fr + 0.7152f * fg + 0.0722f * fb
                                fr = clamp01(luma + (fr - luma) * 1.32f)
                                fg = clamp01(luma + (fg - luma) * 1.32f)
                                fb = clamp01(luma + (fb - luma) * 1.32f)
                                fr = clamp01((fr - 0.5f) * 1.08f + 0.51f)
                                fg = clamp01((fg - 0.5f) * 1.08f + 0.51f)
                                fb = clamp01((fb - 0.5f) * 1.08f + 0.51f)
                            }
                            PhotoFilter.WARM -> {
                                fr = clamp01(fr * 1.12f + 0.01f)
                                fg = clamp01(fg * 1.02f)
                                fb = clamp01(fb * 0.88f)
                            }
                            PhotoFilter.COOL -> {
                                fr = clamp01(fr * 0.90f)
                                fg = clamp01(fg * 1.01f)
                                fb = clamp01(fb * 1.12f + 0.01f)
                            }
                            PhotoFilter.MONO -> {
                                val gray = 0.2126f * fr + 0.7152f * fg + 0.0722f * fb
                                val c = clamp01((gray - 0.5f) * 1.12f + 0.5f)
                                fr = c; fg = c; fb = c
                            }
                            PhotoFilter.SILVERTONE -> {
                                val gray = 0.2126f * fr + 0.7152f * fg + 0.0722f * fb
                                val c = clamp01((gray - 0.5f) * 1.10f + 0.52f)
                                fr = clamp01(c * 1.08f)
                                fg = c
                                fb = clamp01(c * 0.86f)
                            }
                            PhotoFilter.NOIR -> {
                                val gray = 0.2126f * fr + 0.7152f * fg + 0.0722f * fb
                                val c = clamp01((gray - 0.5f) * 1.5f + 0.47f)
                                fr = c; fg = c; fb = c
                            }
                            PhotoFilter.DRAMATIC -> {
                                val luma = 0.2126f * fr + 0.7152f * fg + 0.0722f * fb
                                fr = clamp01(((luma + (fr - luma) * 0.72f) - 0.5f) * 1.36f + 0.5f)
                                fg = clamp01(((luma + (fg - luma) * 0.72f) - 0.5f) * 1.36f + 0.5f)
                                fb = clamp01(((luma + (fb - luma) * 0.72f) - 0.5f) * 1.36f + 0.5f)
                            }
                            PhotoFilter.DRAMATIC_WARM -> {
                                val luma = 0.2126f * fr + 0.7152f * fg + 0.0722f * fb
                                fr = clamp01(((luma + (fr - luma) * 0.8f) - 0.5f) * 1.32f + 0.5f)
                                fg = clamp01(((luma + (fg - luma) * 0.8f) - 0.5f) * 1.32f + 0.5f)
                                fb = clamp01(((luma + (fb - luma) * 0.8f) - 0.5f) * 1.32f + 0.5f)
                                fr = clamp01(fr * 1.10f + 0.01f)
                                fb = clamp01(fb * 0.90f)
                            }
                            PhotoFilter.DRAMATIC_COOL -> {
                                val luma = 0.2126f * fr + 0.7152f * fg + 0.0722f * fb
                                fr = clamp01(((luma + (fr - luma) * 0.8f) - 0.5f) * 1.32f + 0.5f)
                                fg = clamp01(((luma + (fg - luma) * 0.8f) - 0.5f) * 1.32f + 0.5f)
                                fb = clamp01(((luma + (fb - luma) * 0.8f) - 0.5f) * 1.32f + 0.5f)
                                fr = clamp01(fr * 0.90f)
                                fb = clamp01(fb * 1.10f + 0.01f)
                            }
                            PhotoFilter.ORIGINAL -> Unit
                        }
                        r = clamp01(r + (fr - r) * filterAmount)
                        g = clamp01(g + (fg - g) * filterAmount)
                        b = clamp01(b + (fb - b) * filterAmount)
                    }

                    // Vignette: positive darkens corners, negative brightens them.
                    if (vignette != 0f) {
                        val dx = (x + 0.5f) * invW - 0.5f
                        val radial = (dx * dx + dy2) * 2f
                        val vf = 1f - vigAmount * radial
                        r = clamp01(r * vf)
                        g = clamp01(g * vf)
                        b = clamp01(b * vf)
                    }

                    out[row + x] = a or
                        ((r * 255f + 0.5f).toInt().coerceIn(0, 255) shl 16) or
                        ((g * 255f + 0.5f).toInt().coerceIn(0, 255) shl 8) or
                        ((b * 255f + 0.5f).toInt().coerceIn(0, 255))
                }
            }

            // Sharpness (positive) / softening (negative) as a 3x3 unsharp pass.
            if (abs(sharpness) > 0.01f) {
                val sharpened = sharpen(out, w, h, sharpness * 1.1f, cancelled) ?: return null
                System.arraycopy(sharpened, 0, out, 0, total)
            }

            val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            bitmap.setPixels(out, 0, w, 0, 0, w, h)
            bitmap.setHasAlpha(src.hasAlpha())
            bitmap
        } catch (_: OutOfMemoryError) {
            null
        } catch (_: IllegalArgumentException) {
            null
        }
    }

    /** 3x3 box blur mixed back into the pixels (unsharp mask / soften). */
    private fun sharpen(
        pixels: IntArray,
        w: Int,
        h: Int,
        amount: Float,
        cancelled: () -> Boolean,
    ): IntArray? {
        val out = IntArray(w * h)
        val positive = amount > 0f
        val soften = if (positive) 0f else (-amount).coerceIn(0f, 1f)
        for (y in 0 until h) {
            if ((y and 31) == 0 && cancelled()) return null
            val y0 = if (y > 0) y - 1 else 0
            val y1 = if (y < h - 1) y + 1 else h - 1
            for (x in 0 until w) {
                val x0 = if (x > 0) x - 1 else 0
                val x1 = if (x < w - 1) x + 1 else w - 1
                val p = pixels[y * w + x]
                val a = p and -0x1000000
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                var sr = 0
                var sg = 0
                var sb = 0
                for (yy in y0..y1) {
                    val row = yy * w
                    for (xx in x0..x1) {
                        val q = pixels[row + xx]
                        sr += (q shr 16) and 0xFF
                        sg += (q shr 8) and 0xFF
                        sb += q and 0xFF
                    }
                }
                val count = ((x1 - x0 + 1) * (y1 - y0 + 1)).toFloat()
                val br = sr / count
                val bg = sg / count
                val bb = sb / count
                val nr: Int
                val ng: Int
                val nb: Int
                if (positive) {
                    nr = (r + amount * (r - br)).roundToInt().coerceIn(0, 255)
                    ng = (g + amount * (g - bg)).roundToInt().coerceIn(0, 255)
                    nb = (b + amount * (b - bb)).roundToInt().coerceIn(0, 255)
                } else {
                    nr = (r + soften * (br - r)).roundToInt().coerceIn(0, 255)
                    ng = (g + soften * (bg - g)).roundToInt().coerceIn(0, 255)
                    nb = (b + soften * (bb - b)).roundToInt().coerceIn(0, 255)
                }
                out[y * w + x] = a or (nr shl 16) or (ng shl 8) or nb
            }
        }
        return out
    }

    // ------------------------------------------------------------------
    // Geometry pass

    private fun geometryPass(src: Bitmap, state: EditState): Bitmap? {
        return try {
            val q = ((state.quarterTurns % 4) + 4) % 4
            val swap = q % 2 == 1
            val w0 = if (swap) src.height else src.width
            val h0 = if (swap) src.width else src.height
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
                    outH = h0
                    outW = (h0 * aspect).roundToInt().coerceIn(1, w0)
                } else {
                    outW = w0
                    outH = (w0 / aspect).roundToInt().coerceIn(1, h0)
                }
            }

            val frame = Bitmap.createBitmap(w0, h0, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(frame)
            val m = Matrix()
            m.postTranslate(-src.width / 2f, -src.height / 2f)
            if (state.flipHorizontal) m.postScale(-1f, 1f)
            m.postRotate(q * 90f + deg)
            m.postScale(cover, cover)
            m.postTranslate(w0 / 2f, h0 / 2f)
            canvas.drawBitmap(src, m, Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG))
            frame.setHasAlpha(src.hasAlpha())

            if (outW == w0 && outH == h0) {
                frame
            } else {
                val x = (w0 - outW) / 2
                val y = (h0 - outH) / 2
                val cropped = Bitmap.createBitmap(frame, x, y, outW, outH)
                frame.recycle()
                cropped
            }
        } catch (_: OutOfMemoryError) {
            null
        } catch (_: IllegalArgumentException) {
            null
        }
    }

    private const val INV255 = 1f / 255f

    private fun clamp01(v: Float): Float =
        if (v < 0f) 0f else if (v > 1f) 1f else v
}
