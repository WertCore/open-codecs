package org.opencodecs.ocphotos

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * iOS-style video trim strip: rounded filmstrip thumbnails, the ranges outside
 * the selection dimmed, white bracket handles at the trim boundaries, a white
 * playhead, and touch dragging for the handles and the playhead.
 *
 * The strip owns no media: the editor feeds it duration, trim bounds, the
 * playhead (from playback progress) and decoded thumbnail tiles.
 */
class TrimStripView(context: Context) : View(context) {

    var durationNs: Long = 0L
        private set
    var trimStartNs: Long = 0L
        private set
    var trimEndNs: Long = 0L
        private set
    var playheadNs: Long = 0L
        private set
    var minRangeNs: Long = 300_000_000L

    var onTrimChanged: ((Long, Long) -> Unit)? = null
    var onTrimCommitted: (() -> Unit)? = null
    var onScrubStart: (() -> Unit)? = null
    var onScrub: ((Long) -> Unit)? = null
    var onScrubEnd: (() -> Unit)? = null

    private var tiles: List<Bitmap> = emptyList()

    private val density = resources.displayMetrics.density
    private val inset = 14f * density
    private val stripHeight = 70f * density
    private val cornerRadius = 10f * density
    private val handleHalf = 22f * density
    private val handleBarWidth = 8f * density
    private val handleTooth = 11f * density
    private val handleToothHeight = 4f * density
    private val playheadWidth = 2.5f * density

    private val stripRect = RectF()
    private val clipPath = Path()
    private val tmpRect = RectF()
    private val srcRect = Rect()

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF1C1C1E.toInt() }
    private val tilePaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val dimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x99000000.toInt() }
    private val whitePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x66000000 }

    private var dragMode = MODE_NONE
    private var dragOffsetNs = 0L
    private var downX = 0f
    private var trimChangedDuringDrag = false

    init {
        isClickable = true
        contentDescription = context.getString(R.string.video_trim)
    }

    /** Replaces the media duration and the selected trim range. */
    fun setTrimRange(startNs: Long, endNs: Long, totalNs: Long) {
        val total = totalNs.coerceAtLeast(0L)
        if (total <= 0L) {
            durationNs = 0L
            trimStartNs = 0L
            trimEndNs = 0L
            invalidate()
            return
        }
        val minRange = minRangeNs.coerceAtMost(total)
        var start = startNs.coerceIn(0L, total - minRange.coerceAtLeast(0L).coerceAtMost(total))
        if (total == 0L) start = 0L
        val maxStart = (total - minRange).coerceAtLeast(0L)
        start = start.coerceIn(0L, maxStart)
        var end = if (endNs <= 0L || endNs > total) total else endNs
        if (end < start + minRange) end = (start + minRange).coerceAtMost(total)
        if (end <= start) end = total
        durationNs = total
        trimStartNs = start
        trimEndNs = end
        playheadNs = playheadNs.coerceIn(trimStartNs, (trimEndNs - 1L).coerceAtLeast(trimStartNs))
        invalidate()
    }

    /** Moves the playhead (presentation time from playback or scrubbing). */
    fun setPlayhead(ns: Long) {
        val clamped = ns.coerceIn(0L, durationNs.coerceAtLeast(0L))
        if (clamped != playheadNs) {
            playheadNs = clamped
            invalidate()
        }
    }

    /** Replaces the thumbnail tiles (one per segment, left to right). */
    fun setTiles(newTiles: List<Bitmap>) {
        val old = tiles
        tiles = newTiles
        for (bmp in old) {
            if (bmp !in newTiles && !bmp.isRecycled) bmp.recycle()
        }
        invalidate()
    }

    /** Frees the decoded thumbnail tiles. */
    fun releaseTiles() {
        setTiles(emptyList())
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val desired = (stripHeight + 20f * density).roundToInt().coerceAtLeast(suggestedMinimumHeight)
        setMeasuredDimension(w, resolveSize(desired, heightMeasureSpec))
    }

    private fun stripLeft(): Float = paddingLeft + inset
    private fun stripRight(): Float = width - paddingRight - inset
    private fun stripTop(): Float = paddingTop + (height - paddingTop - paddingBottom - stripHeight) / 2f
    private fun stripBottom(): Float = stripTop() + stripHeight

    private fun xOf(ns: Long): Float {
        val l = stripLeft()
        val span = (stripRight() - l).coerceAtLeast(1f)
        if (durationNs <= 0L) return l
        return l + span * ns.coerceIn(0L, durationNs).toFloat() / durationNs.toFloat()
    }

    private fun nsOf(x: Float): Long {
        val l = stripLeft()
        val span = (stripRight() - l).coerceAtLeast(1f)
        if (durationNs <= 0L) return 0L
        val frac = ((x - l) / span).coerceIn(0f, 1f)
        return (frac * durationNs.toFloat()).toLong().coerceIn(0L, durationNs)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val l = stripLeft()
        val r = stripRight()
        val t = stripTop()
        val b = stripBottom()
        if (r <= l || b <= t) return
        stripRect.set(l, t, r, b)
        clipPath.reset()
        clipPath.addRoundRect(stripRect, cornerRadius, cornerRadius, Path.Direction.CW)

        canvas.save()
        canvas.clipPath(clipPath)
        canvas.drawRoundRect(stripRect, cornerRadius, cornerRadius, bgPaint)
        val tileCount = tiles.size
        if (tileCount > 0) {
            val seg = (r - l) / tileCount.toFloat()
            val stripH = b - t
            for (i in 0 until tileCount) {
                val tile = tiles[i]
                if (tile.isRecycled || tile.width <= 0 || tile.height <= 0) continue
                val dl = l + seg * i
                val dr = dl + seg
                val dstAspect = seg / stripH
                val srcAspect = tile.width.toFloat() / tile.height.toFloat()
                if (srcAspect > dstAspect) {
                    val sw = (tile.height * dstAspect).roundToInt().coerceAtLeast(1).coerceAtMost(tile.width)
                    val sx = (tile.width - sw) / 2
                    srcRect.set(sx, 0, sx + sw, tile.height)
                } else {
                    val sh = (tile.width / dstAspect).roundToInt().coerceAtLeast(1).coerceAtMost(tile.height)
                    val sy = (tile.height - sh) / 2
                    srcRect.set(0, sy, tile.width, sy + sh)
                }
                tmpRect.set(dl, t, dr, b)
                canvas.drawBitmap(tile, srcRect, tmpRect, tilePaint)
            }
        }
        if (durationNs > 0L && trimEndNs > trimStartNs) {
            val xs = xOf(trimStartNs)
            val xe = xOf(trimEndNs)
            if (xs > l) canvas.drawRect(l, t, xs, b, dimPaint)
            if (xe < r) canvas.drawRect(xe, t, r, b, dimPaint)
        }
        canvas.restore()

        if (durationNs <= 0L) return

        // Playhead: white bar with a soft dark outline so it reads over bright
        // thumbnails.
        val rangeStart = if (trimEndNs > trimStartNs) trimStartNs else 0L
        val rangeEnd = if (trimEndNs > trimStartNs) trimEndNs else durationNs
        val xp = xOf(playheadNs.coerceIn(rangeStart, rangeEnd))
        val shadowW = playheadWidth + 3f * density
        canvas.drawRoundRect(xp - shadowW / 2f, t - 4f * density, xp + shadowW / 2f, b + 4f * density,
            shadowW / 2f, shadowW / 2f, shadowPaint)
        canvas.drawRoundRect(xp - playheadWidth / 2f, t - 4f * density, xp + playheadWidth / 2f, b + 4f * density,
            playheadWidth / 2f, playheadWidth / 2f, whitePaint)

        // Bracket handles: a white rounded bar on each boundary with short
        // inward teeth at the top and bottom.
        val xs = xOf(rangeStart)
        val xe = xOf(rangeEnd)
        val halfBar = handleBarWidth / 2f
        val barL = xs - halfBar
        canvas.drawRoundRect(barL, t, barL + handleBarWidth, b, halfBar, halfBar, whitePaint)
        canvas.drawRoundRect(xs + halfBar - 0.5f, t, xs + handleTooth, t + handleToothHeight,
            handleToothHeight / 2f, handleToothHeight / 2f, whitePaint)
        canvas.drawRoundRect(xs + halfBar - 0.5f, b - handleToothHeight, xs + handleTooth, b,
            handleToothHeight / 2f, handleToothHeight / 2f, whitePaint)

        val barR = xe - halfBar
        canvas.drawRoundRect(barR, t, barR + handleBarWidth, b, halfBar, halfBar, whitePaint)
        canvas.drawRoundRect(xe - handleTooth, t, xe - halfBar + 0.5f, t + handleToothHeight,
            handleToothHeight / 2f, handleToothHeight / 2f, whitePaint)
        canvas.drawRoundRect(xe - handleTooth, b - handleToothHeight, xe - halfBar + 0.5f, b,
            handleToothHeight / 2f, handleToothHeight / 2f, whitePaint)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!isEnabled || durationNs <= 0L) return false
        val x = event.x
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val xs = xOf(trimStartNs)
                val xe = xOf(trimEndNs)
                val distS = abs(x - xs)
                val distE = abs(x - xe)
                dragMode = when {
                    distS <= handleHalf && distS <= distE -> {
                        dragOffsetNs = nsOf(x) - trimStartNs
                        MODE_START
                    }
                    distE <= handleHalf -> {
                        dragOffsetNs = nsOf(x) - trimEndNs
                        MODE_END
                    }
                    x >= stripLeft() && x <= stripRight() -> {
                        dragOffsetNs = 0L
                        MODE_PLAYHEAD
                    }
                    else -> return false
                }
                downX = x
                trimChangedDuringDrag = false
                parent?.requestDisallowInterceptTouchEvent(true)
                isPressed = true
                if (dragMode == MODE_PLAYHEAD) {
                    onScrubStart?.invoke()
                    scrubTo(x)
                }
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                when (dragMode) {
                    MODE_START -> dragStart(x)
                    MODE_END -> dragEnd(x)
                    MODE_PLAYHEAD -> scrubTo(x)
                    else -> return false
                }
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                val mode = dragMode
                dragMode = MODE_NONE
                isPressed = false
                parent?.requestDisallowInterceptTouchEvent(false)
                when (mode) {
                    MODE_START, MODE_END -> {
                        if (trimChangedDuringDrag) onTrimCommitted?.invoke()
                        if (abs(x - downX) < density && event.actionMasked == MotionEvent.ACTION_UP) performClick()
                    }
                    MODE_PLAYHEAD -> {
                        if (event.actionMasked == MotionEvent.ACTION_UP) performClick()
                        onScrubEnd?.invoke()
                    }
                    else -> {}
                }
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean = super.performClick()

    private fun scrubTo(x: Float) {
        val minEnd = (trimEndNs - 1L).coerceAtLeast(trimStartNs)
        val target = nsOf(x).coerceIn(trimStartNs, minEnd)
        if (target != playheadNs) {
            playheadNs = target
            invalidate()
        }
        onScrub?.invoke(target)
    }

    private fun dragStart(x: Float) {
        val minRange = minRangeNs.coerceAtMost(durationNs)
        val requested = nsOf(x) - dragOffsetNs
        val maxStart = (trimEndNs - minRange).coerceAtLeast(0L)
        val start = requested.coerceIn(0L, maxStart)
        if (start != trimStartNs) {
            trimStartNs = start
            if (playheadNs < start) playheadNs = start
            trimChangedDuringDrag = true
            invalidate()
            onTrimChanged?.invoke(trimStartNs, trimEndNs)
        }
    }

    private fun dragEnd(x: Float) {
        val minRange = minRangeNs.coerceAtMost(durationNs)
        val requested = nsOf(x) - dragOffsetNs
        val minEnd = (trimStartNs + minRange).coerceAtMost(durationNs)
        val end = requested.coerceIn(minEnd, durationNs)
        if (end != trimEndNs) {
            trimEndNs = end
            if (playheadNs >= end) playheadNs = (end - 1L).coerceAtLeast(trimStartNs)
            trimChangedDuringDrag = true
            invalidate()
            onTrimChanged?.invoke(trimStartNs, trimEndNs)
        }
    }

    private companion object {
        const val MODE_NONE = 0
        const val MODE_START = 1
        const val MODE_END = 2
        const val MODE_PLAYHEAD = 3
    }
}
