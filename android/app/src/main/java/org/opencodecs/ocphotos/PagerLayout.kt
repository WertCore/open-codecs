package org.opencodecs.ocphotos

import android.animation.Animator
import android.animation.AnimatorListenerAdapter
import android.animation.ValueAnimator
import android.content.Context
import android.view.MotionEvent
import android.view.VelocityTracker
import android.view.View
import android.view.ViewConfiguration
import android.view.animation.DecelerateInterpolator
import android.widget.FrameLayout
import kotlin.math.abs
import kotlin.math.max

/**
 * Hand-rolled swipe pager (no ViewPager/AndroidX): keeps the current page and
 * its immediate neighbours attached and drags them sideways.  Dragging down
 * lets go of the photo and closes the viewer; dragging up asks for the info.
 * Once the photo is zoomed in, all of this goes to the photo instead.
 *
 * Pages are moved by translation, so a drag draws them again but never measures
 * or lays them out.
 */
class PagerLayout(context: Context) : FrameLayout(context) {

    var pageCount: Int = 0
    var currentItem: Int = 0
    var createPage: ((Int) -> View)? = null
    var destroyPage: ((Int, View) -> Unit)? = null
    var isCurrentZoomed: (() -> Boolean)? = null
    var onPageSelected: ((Int) -> Unit)? = null
    var onDismissStart: (() -> Unit)? = null
    var onDismissProgress: ((Float) -> Unit)? = null
    var onDismissCancelled: (() -> Unit)? = null
    var onDismissGesture: (() -> Unit)? = null
    var onSwipeUp: (() -> Unit)? = null

    private val pages = mutableMapOf<Int, View>()
    private var dragX = 0f
    private var dismissX = 0f
    private var dismissY = 0f
    private var downX = 0f
    private var downY = 0f
    private var mode = MODE_NONE
    private var animator: ValueAnimator? = null
    private var velocity: VelocityTracker? = null
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop.toFloat()
    private val minFling = ViewConfiguration.get(context).scaledMinimumFlingVelocity * 4f
    private val gap = Ui.dp(context, 16)

    fun jumpTo(position: Int) {
        if (pageCount <= 0) return
        animator?.cancel()
        currentItem = position.coerceIn(0, pageCount - 1)
        dragX = 0f
        dismissX = 0f
        dismissY = 0f
        ensurePages()
        onPageSelected?.invoke(currentItem)
    }

    fun ensurePages() {
        if (pageCount <= 0) {
            clearPages()
            return
        }
        currentItem = currentItem.coerceIn(0, pageCount - 1)
        val wanted = (currentItem - 1..currentItem + 1).filter { it in 0 until pageCount }.toSet()
        pages.keys.toList().filter { it !in wanted }.forEach { pos ->
            val view = pages.remove(pos) ?: return@forEach
            destroyPage?.invoke(pos, view)
            removeView(view)
        }
        for (pos in wanted) {
            if (pos in pages) continue
            val view = createPage?.invoke(pos) ?: continue
            pages[pos] = view
            addView(view, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
        }
        place()
    }

    /**
     * Tears down every attached page and its holder (used after a delete,
     * when every position shifts).  The caller then sets [pageCount] and
     * calls [ensurePages] to rebuild from scratch.
     */
    fun clearPages() {
        animator?.cancel()
        dragX = 0f
        dismissX = 0f
        dismissY = 0f
        for (pos in pages.keys.toList()) {
            val view = pages.remove(pos) ?: continue
            destroyPage?.invoke(pos, view)
            removeView(view)
        }
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (w > 0 && h > 0) {
            // Pages must not be added in the middle of a layout.
            post { ensurePages() }
            place()
        }
    }

    private fun place() {
        for ((pos, view) in pages) {
            val current = pos == currentItem
            view.translationX = (pos - currentItem) * (width + gap) + dragX + if (current) dismissX else 0f
            view.translationY = if (current) dismissY else 0f
            val scale = if (current && height > 0) 1f - (dismissY / height * 0.5f).coerceIn(0f, 0.4f) else 1f
            view.scaleX = scale
            view.scaleY = scale
            // The neighbours stay out of sight while the photo is let go.
            view.visibility = if (current || dismissY == 0f) View.VISIBLE else View.INVISIBLE
            // Only the page on screen is there for a screen reader.
            view.importantForAccessibility = if (current) {
                View.IMPORTANT_FOR_ACCESSIBILITY_AUTO
            } else {
                View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
            }
        }
    }

    override fun onInterceptTouchEvent(ev: MotionEvent): Boolean {
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = ev.x; downY = ev.y; mode = MODE_NONE
                animator?.cancel()
                velocity?.recycle()
                velocity = VelocityTracker.obtain().apply { addMovement(ev) }
                return false
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                mode = MODE_NONE
                return false
            }
            MotionEvent.ACTION_MOVE -> {
                velocity?.addMovement(ev)
                if (ev.pointerCount > 1) return false
                return recognize(ev)
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> mode = MODE_NONE
        }
        return false
    }

    /** Finds out what a drag is for. Returns true once that is known. */
    private fun recognize(ev: MotionEvent): Boolean {
        if (mode != MODE_NONE) return true
        if (isCurrentZoomed?.invoke() == true) return false
        val dx = ev.x - downX
        val dy = ev.y - downY
        mode = when {
            abs(dx) > touchSlop && abs(dx) > 1.4f * abs(dy) -> MODE_PAGER
            dy > touchSlop && dy > 1.4f * abs(dx) -> MODE_DISMISS
            dy < -touchSlop && -dy > 1.4f * abs(dx) -> MODE_UP
            else -> return false
        }
        if (mode == MODE_DISMISS) onDismissStart?.invoke()
        return true
    }

    override fun onTouchEvent(ev: MotionEvent): Boolean {
        velocity?.addMovement(ev)
        when (ev.actionMasked) {
            // Nothing on the page took the touch, as with one that only has an
            // error message. It can be left all the same.
            MotionEvent.ACTION_DOWN -> return true
            MotionEvent.ACTION_MOVE -> {
                if (!recognize(ev)) return true
                val dx = ev.x - downX
                val dy = ev.y - downY
                when (mode) {
                    MODE_PAGER -> {
                        val atEnd = (currentItem == 0 && dx > 0) || (currentItem == pageCount - 1 && dx < 0)
                        dragX = if (atEnd) dx * 0.35f else dx
                        place()
                    }
                    MODE_DISMISS -> {
                        dismissX = dx
                        dismissY = max(0f, dy)
                        onDismissProgress?.invoke(if (height > 0) dismissY / height else 0f)
                        place()
                    }
                    MODE_UP -> Unit
                    else -> return false
                }
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (mode == MODE_NONE) return false
                settle(ev.y - downY, ev.actionMasked == MotionEvent.ACTION_CANCEL)
                return true
            }
            else -> return mode != MODE_NONE
        }
    }

    private fun settle(dy: Float, cancelled: Boolean) {
        val settleMode = mode
        mode = MODE_NONE
        val tracker = velocity
        tracker?.computeCurrentVelocity(1000)
        val (vx, vy) = if (cancelled || tracker == null) 0f to 0f else tracker.xVelocity to tracker.yVelocity
        when (settleMode) {
            MODE_PAGER -> {
                val target = if (cancelled) currentItem else {
                    pageAfterDrag(currentItem, pageCount, dragX, vx, width.toFloat(), minFling)
                }
                val from = dragX
                val to = (currentItem - target) * (width + gap).toFloat()
                animate(220L, { dragX = from + (to - from) * it }) {
                    dragX = 0f
                    if (target != currentItem) {
                        currentItem = target
                        ensurePages()
                        onPageSelected?.invoke(currentItem)
                    } else {
                        place()
                    }
                }
            }
            MODE_DISMISS -> {
                val leave = !cancelled && vy > -minFling && (dismissY > height * 0.18f || vy > minFling)
                val (fromX, fromY) = dismissX to dismissY
                val toY = if (leave) height.toFloat() else 0f
                val toX = if (leave) dismissX else 0f
                animate(if (leave) 180L else 220L, {
                    dismissX = fromX + (toX - fromX) * it
                    dismissY = fromY + (toY - fromY) * it
                    onDismissProgress?.invoke(if (height > 0) dismissY / height else 0f)
                }) {
                    if (leave) onDismissGesture?.invoke() else onDismissCancelled?.invoke()
                }
            }
            MODE_UP -> if (!cancelled && -dy > touchSlop * 4) onSwipeUp?.invoke()
        }
    }

    private fun animate(durationMs: Long, step: (Float) -> Unit, end: () -> Unit) {
        animator?.cancel()
        animator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = durationMs
            interpolator = DecelerateInterpolator()
            addUpdateListener {
                step(it.animatedValue as Float)
                place()
            }
            // Also after a cancel, when a new touch comes before the end.
            addListener(object : AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: Animator) = end()
            })
            start()
        }
    }

    override fun onDetachedFromWindow() {
        velocity?.recycle()
        velocity = null
        super.onDetachedFromWindow()
    }

    private companion object {
        const val MODE_NONE = 0
        const val MODE_PAGER = 1
        const val MODE_DISMISS = 2
        const val MODE_UP = 3
    }
}
