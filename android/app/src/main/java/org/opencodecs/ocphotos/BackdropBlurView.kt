package org.opencodecs.ocphotos

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.SystemClock
import android.view.View
import kotlin.math.max

/**
 * Frosted-glass backdrop for the gallery header: captures the scrolling
 * content behind the header into a low-resolution bitmap, box-blurs it
 * and stretches it back behind the translucent header chrome.  Works on
 * every supported API level (no RenderScript / RenderEffect dependency)
 * and is cheap enough to refresh while the grid scrolls.
 */
class BackdropBlurView(context: Context) : View(context) {

    /** The view whose content is sampled (the photo grid). */
    var source: View? = null

    /** Opaque fill used for parts of the sampled area with no content. */
    var fillColor: Int = Color.BLACK

    private var blurred: Bitmap? = null
    private var pixels = IntArray(0)
    private var scratch = IntArray(0)
    private var dirty = true
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)

    private var sampledMs = 0L
    private var sampleLater = false
    private val sample = Runnable {
        sampleLater = false
        dirty = true
        invalidate()
    }

    /**
     * Request a fresh blur sample.  While the grid scrolls, this is called for
     * every frame; behind a blur, 30 samples a second look the same and cost
     * half of what 60 do, or a quarter of 120.
     */
    fun markDirty() {
        if (sampleLater) return
        val wait = sampledMs + SAMPLE_MS - SystemClock.uptimeMillis()
        if (wait <= 0) {
            sample.run()
        } else {
            sampleLater = true
            postDelayed(sample, wait)
        }
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(sample)
        sampleLater = false
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        val src = source ?: return
        val w = width
        val h = height
        if (w <= 0 || h <= 0) return
        val bw = max(1, w / DOWNSCALE)
        val bh = max(1, h / DOWNSCALE)
        var bmp = blurred
        if (bmp == null || bmp.width != bw || bmp.height != bh) {
            bmp?.recycle()
            bmp = Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888)
            blurred = bmp
            pixels = IntArray(bw * bh)
            scratch = IntArray(bw * bh)
            dirty = true
        }
        if (dirty) {
            dirty = false
            sampledMs = SystemClock.uptimeMillis()
            bmp.eraseColor(fillColor)
            val c = Canvas(bmp)
            c.scale(1f / DOWNSCALE, 1f / DOWNSCALE)
            val srcLoc = IntArray(2)
            val selfLoc = IntArray(2)
            src.getLocationInWindow(srcLoc)
            getLocationInWindow(selfLoc)
            c.translate(
                (srcLoc[0] - selfLoc[0]).toFloat(),
                (srcLoc[1] - selfLoc[1]).toFloat(),
            )
            src.draw(c)
            blurInPlace(bmp)
        }
        canvas.drawBitmap(bmp, null, RectF(0f, 0f, w.toFloat(), h.toFloat()), paint)
    }

    private fun blurInPlace(bitmap: Bitmap) {
        val w = bitmap.width
        val h = bitmap.height
        val r = max(2, (BLUR_RADIUS_DP * resources.displayMetrics.density / DOWNSCALE).toInt())
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        repeat(2) {
            boxBlurHorizontal(pixels, scratch, w, h, r)
            boxBlurVertical(scratch, pixels, w, h, r)
        }
        bitmap.setPixels(pixels, 0, w, 0, 0, w, h)
    }

    private fun boxBlurHorizontal(src: IntArray, dst: IntArray, w: Int, h: Int, r: Int) {
        val div = 2 * r + 1
        val inv = 1f / div
        for (y in 0 until h) {
            val row = y * w
            var sa = 0
            var sr = 0
            var sg = 0
            var sb = 0
            for (i in -r..r) {
                val p = src[row + i.coerceIn(0, w - 1)]
                sa += (p ushr 24) and 0xFF
                sr += (p ushr 16) and 0xFF
                sg += (p ushr 8) and 0xFF
                sb += p and 0xFF
            }
            for (x in 0 until w) {
                dst[row + x] = ((sa * inv).toInt() shl 24) or
                    ((sr * inv).toInt() shl 16) or
                    ((sg * inv).toInt() shl 8) or
                    (sb * inv).toInt()
                val out = src[row + (x - r).coerceIn(0, w - 1)]
                val ins = src[row + (x + r + 1).coerceIn(0, w - 1)]
                sa += ((ins ushr 24) and 0xFF) - ((out ushr 24) and 0xFF)
                sr += ((ins ushr 16) and 0xFF) - ((out ushr 16) and 0xFF)
                sg += ((ins ushr 8) and 0xFF) - ((out ushr 8) and 0xFF)
                sb += (ins and 0xFF) - (out and 0xFF)
            }
        }
    }

    private fun boxBlurVertical(src: IntArray, dst: IntArray, w: Int, h: Int, r: Int) {
        val div = 2 * r + 1
        val inv = 1f / div
        for (x in 0 until w) {
            var sa = 0
            var sr = 0
            var sg = 0
            var sb = 0
            for (i in -r..r) {
                val p = src[i.coerceIn(0, h - 1) * w + x]
                sa += (p ushr 24) and 0xFF
                sr += (p ushr 16) and 0xFF
                sg += (p ushr 8) and 0xFF
                sb += p and 0xFF
            }
            for (y in 0 until h) {
                dst[y * w + x] = ((sa * inv).toInt() shl 24) or
                    ((sr * inv).toInt() shl 16) or
                    ((sg * inv).toInt() shl 8) or
                    (sb * inv).toInt()
                val out = src[(y - r).coerceIn(0, h - 1) * w + x]
                val ins = src[(y + r + 1).coerceIn(0, h - 1) * w + x]
                sa += ((ins ushr 24) and 0xFF) - ((out ushr 24) and 0xFF)
                sr += ((ins ushr 16) and 0xFF) - ((out ushr 16) and 0xFF)
                sg += ((ins ushr 8) and 0xFF) - ((out ushr 8) and 0xFF)
                sb += (ins and 0xFF) - (out and 0xFF)
            }
        }
    }

    private companion object {
        const val SAMPLE_MS = 32L
        const val DOWNSCALE = 5
        const val BLUR_RADIUS_DP = 18f
    }
}
