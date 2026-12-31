package org.opencodecs.ocphotos

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.os.Bundle
import android.view.GestureDetector
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.accessibility.AccessibilityNodeInfo
import android.widget.OverScroller
import kotlin.math.abs
import kotlin.math.max

/**
 * The strip of thumbnails under a photo.  The current one is in the middle and
 * larger; dragging the strip leafs through the photos, and a tap goes to one.
 *
 * It draws only what is on screen, so it costs the same for ten photos and for
 * fifty thousand.
 */
class FilmstripView(context: Context, private val thumbs: ThumbLoader) : View(context) {

    /** The user moved to another item. */
    var onSelect: ((Int) -> Unit)? = null

    private var items: List<PhotoItem> = emptyList()
    private var current = 0
    private var offset = 0f

    private val density = resources.displayMetrics.density
    private val itemWidth = 24f * density
    private val itemHeight = 36f * density
    private val step = itemWidth + 2f * density
    private val currentExtra = 16f * density
    private var geometry = FilmstripGeometry(0, 0, step)

    private val scroller = OverScroller(context)
    private var touching = false

    /** Bitmaps of the visible items; the loader's cache may drop them. */
    private val shown = HashMap<Int, Bitmap>()
    private val waiting = HashSet<Int>()

    private val imagePaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val emptyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF2C2C2E.toInt() }
    private val source = Rect()
    private val target = RectF()
    private val clip = Path()

    private val gestures = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDown(e: MotionEvent): Boolean {
            scroller.forceFinished(true)
            return true
        }

        override fun onSingleTapUp(e: MotionEvent): Boolean {
            geometry.indexAtX(e.x, offset)?.let { goTo(it) }
            return true
        }

        override fun onScroll(e1: MotionEvent?, e2: MotionEvent, dx: Float, dy: Float): Boolean {
            parent?.requestDisallowInterceptTouchEvent(true)
            moveTo(offset + dx)
            return true
        }

        override fun onFling(e1: MotionEvent?, e2: MotionEvent, vx: Float, vy: Float): Boolean {
            scroller.fling(offset.toInt(), 0, (-vx).toInt(), 0, 0, geometry.maxOffset.toInt(), 0, 0)
            postInvalidateOnAnimation()
            return true
        }
    })

    init {
        isClickable = true
        isFocusable = true
        contentDescription = context.getString(R.string.thumbnail_strip)
    }

    fun setItems(list: List<PhotoItem>, index: Int) {
        thumbs.release(this)
        shown.clear()
        waiting.clear()
        items = list
        current = index
        scroller.forceFinished(true)
        geometry = FilmstripGeometry(items.size, width, step)
        offset = geometry.offsetOf(current)
        invalidate()
    }

    /** Follows the pager; while the user moves the strip, the pager follows it. */
    fun setCurrent(index: Int) {
        if (index == current && !isMoving()) return
        current = index
        if (!isMoving()) {
            val from = offset.toInt()
            scroller.startScroll(from, 0, geometry.offsetOf(index).toInt() - from, 0, 220)
        }
        postInvalidateOnAnimation()
    }

    private var flinging = false
    private fun isMoving(): Boolean = touching || flinging

    private fun goTo(index: Int) {
        if (index == current) return
        flinging = false
        select(index)
        val from = offset.toInt()
        scroller.startScroll(from, 0, geometry.offsetOf(index).toInt() - from, 0, 220)
        postInvalidateOnAnimation()
    }

    private fun moveTo(value: Float) {
        offset = value.coerceIn(0f, geometry.maxOffset)
        val index = geometry.indexAt(offset)
        if (index != current) {
            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            select(index)
        }
        invalidate()
    }

    private fun select(index: Int) {
        current = index
        onSelect?.invoke(index)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                touching = true
                flinging = false
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                val before = scroller.isFinished
                gestures.onTouchEvent(event)
                touching = false
                flinging = before && !scroller.isFinished && abs(scroller.finalX - offset) > step
                if (scroller.isFinished) settle()
                return true
            }
        }
        return gestures.onTouchEvent(event)
    }

    /** Puts the current item exactly in the middle. */
    private fun settle() {
        flinging = false
        val from = offset.toInt()
        val distance = geometry.offsetOf(current).toInt() - from
        if (distance != 0) scroller.startScroll(from, 0, distance, 0, 160)
        postInvalidateOnAnimation()
    }

    override fun computeScroll() {
        if (!scroller.computeScrollOffset()) {
            if (flinging) settle()
            return
        }
        if (flinging) moveTo(scroller.currX.toFloat()) else offset = scroller.currX.toFloat()
        postInvalidateOnAnimation()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        setMeasuredDimension(
            MeasureSpec.getSize(widthMeasureSpec),
            resolveSize((itemHeight + 12f * density).toInt(), heightMeasureSpec),
        )
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        geometry = FilmstripGeometry(items.size, w, step)
        scroller.forceFinished(true)
        offset = geometry.offsetOf(current)
    }

    override fun onDraw(canvas: Canvas) {
        val range = geometry.visible(offset)
        if (range.isEmpty()) return
        shown.keys.retainAll { it in range }
        if (waiting.any { it !in range }) {
            thumbs.release(this)
            waiting.clear()
        }
        val centerY = height / 2f
        for (index in range) {
            // The current item is wider and pushes its neighbours apart, less so
            // the further the strip is from it.
            val distance = (geometry.offsetOf(index) - offset) / step
            val nearness = max(0f, 1f - abs(distance))
            val push = distance.coerceIn(-1f, 1f) * (currentExtra / 2f + 3f * density)
            val x = geometry.centerX(index, offset) + push
            val half = (itemWidth + currentExtra * nearness) / 2f
            target.set(x - half, centerY - itemHeight / 2f, x + half, centerY + itemHeight / 2f)
            draw(canvas, index)
        }
    }

    private fun draw(canvas: Canvas, index: Int) {
        val radius = 4f * density
        val bitmap = bitmapOf(index)
        if (bitmap == null) {
            canvas.drawRoundRect(target, radius, radius, emptyPaint)
            return
        }
        // The middle of the picture, in the shape of the item.
        val scale = max(target.width() / bitmap.width, target.height() / bitmap.height)
        val w = (target.width() / scale).toInt().coerceIn(1, bitmap.width)
        val h = (target.height() / scale).toInt().coerceIn(1, bitmap.height)
        val left = (bitmap.width - w) / 2
        val top = (bitmap.height - h) / 2
        source.set(left, top, left + w, top + h)
        canvas.save()
        clip.rewind()
        clip.addRoundRect(target, radius, radius, Path.Direction.CW)
        canvas.clipPath(clip)
        canvas.drawBitmap(bitmap, source, target, imagePaint)
        canvas.restore()
    }

    private fun bitmapOf(index: Int): Bitmap? {
        shown[index]?.let { return it }
        val item = items[index]
        thumbs.cached(item)?.let {
            shown[index] = it
            return it
        }
        if (waiting.add(index)) {
            val list = items
            thumbs.load(item, itemHeight.toInt(), this) { bitmap ->
                if (items === list) {
                    waiting.remove(index)
                    shown[index] = bitmap
                    invalidate()
                }
            }
        }
        return null
    }

    override fun onDetachedFromWindow() {
        thumbs.release(this)
        waiting.clear()
        super.onDetachedFromWindow()
    }

    // A screen reader uses the strip like a slider.

    override fun onInitializeAccessibilityNodeInfo(info: AccessibilityNodeInfo) {
        super.onInitializeAccessibilityNodeInfo(info)
        info.className = "android.widget.SeekBar"
        if (items.isEmpty()) return
        @Suppress("DEPRECATION")
        info.rangeInfo = AccessibilityNodeInfo.RangeInfo.obtain(
            AccessibilityNodeInfo.RangeInfo.RANGE_TYPE_INT, 1f, items.size.toFloat(), current + 1f,
        )
        info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_FORWARD)
        info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_BACKWARD)
    }

    override fun performAccessibilityAction(action: Int, arguments: Bundle?): Boolean {
        val index = when (action) {
            AccessibilityNodeInfo.ACTION_SCROLL_FORWARD -> current + 1
            AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD -> current - 1
            else -> return super.performAccessibilityAction(action, arguments)
        }
        if (index !in items.indices) return false
        goTo(index)
        return true
    }
}
