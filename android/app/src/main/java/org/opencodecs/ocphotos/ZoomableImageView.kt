package org.opencodecs.ocphotos

import android.content.Context
import android.graphics.Matrix
import android.graphics.RectF
import android.util.AttributeSet
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.VelocityTracker
import android.view.ViewConfiguration
import android.widget.ImageView
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * Full-screen photo surface with pinch zoom, one-finger pan while
 * zoomed (with fling/inertia decay on release), button/slider zoom
 * via [zoomBy]/[setZoomMultiple], and double-tap cycling
 * fit -> 2x fit -> 1:1 -> fit.  Zoom is clamped to
 * `[fit, fit * MAX_ZOOM]`, panning is clamped so photo edges stay
 * reachable (and centred when smaller than the view), and a size
 * change (rotation) recomputes `fitScale` for the new view size
 * while preserving the relative zoom and image-centre position.
 */
class ZoomableImageView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : ImageView(context, attrs) {

    private val matrix = Matrix()
    private val rect = RectF()
    private val values = FloatArray(9)

    private var fitScale = 1f
    private var currentScale = 1f
    private var needsFit = true

    /** Notified after every zoom/pan change: (multiple-of-fit, fitScale). */
    var onZoomChanged: ((multiple: Float, fitScale: Float) -> Unit)? = null

    /** Single tap (confirmed, not part of a double-tap): viewer chrome toggle. */
    var onSingleTap: (() -> Unit)? = null

    /** The photo is held (true), until the finger leaves or moves away (false). */
    var onHold: ((Boolean) -> Unit)? = null
    private var held = false

    private var velocityTracker: VelocityTracker? = null
    private var flingRunnable: Runnable? = null
    private var flingVelX = 0f
    private var flingVelY = 0f
    private var flingLastNs = 0L

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                cancelFling()
                zoomBy(detector.scaleFactor, detector.focusX, detector.focusY)
                return true
            }
        },
    )

    private val gestureDetector = GestureDetector(
        context,
        object : GestureDetector.SimpleOnGestureListener() {
            override fun onSingleTapConfirmed(e: MotionEvent): Boolean {
                onSingleTap?.invoke()
                return true
            }

            override fun onLongPress(e: MotionEvent) {
                if (scaleDetector.isInProgress || zoomMultiple() > 1.01f) return
                held = true
                parent?.requestDisallowInterceptTouchEvent(true)
                onHold?.invoke(true)
            }

            override fun onDoubleTap(e: MotionEvent): Boolean {
                // Cycle: fit -> 2x fit -> 1:1 (or 4x fit when the fit
                // scale is already >= 1) -> fit.
                val ratio = zoomMultiple()
                when {
                    ratio <= 1.01f -> zoomBy(2f, e.x, e.y)
                    ratio <= 2.01f -> {
                        if (fitScale < 0.5f) zoomToAbsolute(1f, e.x, e.y)
                        else zoomBy(2f, e.x, e.y)
                    }
                    else -> resetZoom()
                }
                return true
            }
        },
    )

    private var downX = 0f
    private var downY = 0f
    private var activePointerId = -1
    private var dragging = false

    init {
        scaleType = ScaleType.MATRIX
        isClickable = true
    }

    /** New bitmap: refit to the view on the next layout pass. */
    fun setPhoto(bitmap: android.graphics.Bitmap?) {
        cancelFling()
        if (bitmap != null) setImageBitmap(bitmap) else setImageDrawable(null)
        needsFit = true
        if (width > 0 && height > 0) fitAndCenter()
        notifyZoom()
    }

    /**
     * The same photo in another resolution: what is zoomed in stays where it is.
     */
    fun replacePhoto(bitmap: android.graphics.Bitmap) {
        val old = drawable
        val ratio = zoomMultiple()
        if (old == null || needsFit || ratio <= 1.01f || width == 0) {
            setPhoto(bitmap)
            return
        }
        // The point of the photo in the middle of the view, from 0 to 1.
        rect.set(0f, 0f, old.intrinsicWidth.toFloat(), old.intrinsicHeight.toFloat())
        matrix.mapRect(rect)
        val centerX = (width / 2f - rect.left) / rect.width()
        val centerY = (height / 2f - rect.top) / rect.height()
        setImageBitmap(bitmap)
        fitAndCenter()
        currentScale = fitScale * ratio
        matrix.reset()
        matrix.postScale(currentScale, currentScale)
        matrix.postTranslate(
            width / 2f - centerX * bitmap.width * currentScale,
            height / 2f - centerY * bitmap.height * currentScale,
        )
        clampPan()
        imageMatrix = matrix
        notifyZoom()
    }

    fun resetZoom() {
        fitAndCenter()
        notifyZoom()
    }

    /** Current zoom as a multiple of the fit-to-screen scale (>= 1). */
    fun zoomMultiple(): Float = if (fitScale > 0f) currentScale / fitScale else 1f

    fun fitScaleValue(): Float = fitScale

    /** Slider/button zoom: [factor] > 1 zooms in, around the view centre. */
    fun zoomBy(factor: Float) {
        zoomBy(factor, width / 2f, height / 2f)
    }

    fun zoomBy(factor: Float, focusX: Float, focusY: Float) {
        val drawable = drawable ?: return
        if (drawable.intrinsicWidth <= 0 || width == 0) return
        if (needsFit) fitAndCenter()
        val target = (currentScale * factor).coerceIn(fitScale, fitScale * MAX_ZOOM)
        applyScaleTo(target, focusX, focusY)
    }

    /** Zoom to an absolute scale (e.g. 1f for true 1:1 pixels). */
    fun zoomToAbsolute(targetScale: Float, focusX: Float, focusY: Float) {
        val drawable = drawable ?: return
        if (drawable.intrinsicWidth <= 0 || width == 0) return
        if (needsFit) fitAndCenter()
        val target = targetScale.coerceIn(fitScale, fitScale * MAX_ZOOM)
        applyScaleTo(target, focusX, focusY)
    }

    /** Zoom to [multiple] x the fit scale, around the view centre. */
    fun setZoomMultiple(multiple: Float) {
        if (needsFit) fitAndCenter()
        zoomToAbsolute(fitScale * multiple.coerceIn(1f, MAX_ZOOM), width / 2f, height / 2f)
    }

    private fun applyScaleTo(target: Float, focusX: Float, focusY: Float) {
        if (currentScale == 0f) return
        val effective = target / currentScale
        if (effective == 1f) return
        matrix.postScale(effective, effective, focusX, focusY)
        currentScale = target
        clampPan()
        imageMatrix = matrix
        notifyZoom()
    }

    fun notifyZoom() {
        onZoomChanged?.invoke(zoomMultiple(), fitScale)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        val drawable = drawable
        if (drawable == null || drawable.intrinsicWidth <= 0 || w == 0) return
        if (needsFit || oldw == 0 || oldh == 0) {
            fitAndCenter()
            return
        }
        // Rotation / resize (review m5: stale fitScale): recompute
        // the fit scale for the new size, keep the relative zoom
        // ratio, and keep the image centre at the same fraction of
        // the view. A fitted (ratio ~1) image simply refits.
        val iw = drawable.intrinsicWidth.toFloat()
        val ih = drawable.intrinsicHeight.toFloat()
        val oldFit = fitScale
        val newFit = min(w / iw, h / ih)
        val ratio = if (oldFit > 0f) (currentScale / oldFit).coerceIn(1f, MAX_ZOOM) else 1f
        rect.set(0f, 0f, iw, ih)
        matrix.mapRect(rect)
        val fracX = rect.centerX() / oldw.toFloat()
        val fracY = rect.centerY() / oldh.toFloat()
        fitScale = newFit
        currentScale = newFit * ratio
        matrix.reset()
        matrix.postScale(currentScale, currentScale, 0f, 0f)
        matrix.postTranslate(fracX * w - iw * currentScale / 2f, fracY * h - ih * currentScale / 2f)
        clampPan()
        imageMatrix = matrix
        notifyZoom()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (velocityTracker == null) velocityTracker = VelocityTracker.obtain()
        velocityTracker?.addMovement(event)
        scaleDetector.onTouchEvent(event)
        gestureDetector.onTouchEvent(event)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                cancelFling()
                activePointerId = event.getPointerId(0)
                downX = event.x
                downY = event.y
                dragging = false
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                // Second finger down (pinch starting): stop any pan
                // so the remaining finger does not inherit a stale
                // anchor when the pinch ends.
                cancelFling()
                dragging = false
                velocityTracker?.clear()
            }
            MotionEvent.ACTION_POINTER_UP -> {
                // Review m5 (pinch-end pan jump): if the active
                // pointer lifts while another remains down (pinch
                // ending with one finger still on screen), re-anchor
                // to the remaining finger instead of jumping from
                // the lifted finger's last position.
                val liftedIndex = event.actionIndex
                val liftedId = event.getPointerId(liftedIndex)
                if (liftedId == activePointerId) {
                    for (i in 0 until event.pointerCount) {
                        if (i != liftedIndex) {
                            activePointerId = event.getPointerId(i)
                            downX = event.getX(i)
                            downY = event.getY(i)
                            dragging = false
                            break
                        }
                    }
                }
            }
            MotionEvent.ACTION_MOVE -> {
                if (scaleDetector.isInProgress) return true
                val idx = event.findPointerIndex(activePointerId)
                if (idx < 0) return true
                val x = event.getX(idx)
                val y = event.getY(idx)
                val dx = x - downX
                val dy = y - downY
                if (currentScale > fitScale * 1.01f &&
                    (abs(dx) > touchSlopPx() || abs(dy) > touchSlopPx())
                ) {
                    dragging = true
                }
                if (dragging) {
                    matrix.postTranslate(dx, dy)
                    clampPan()
                    imageMatrix = matrix
                    downX = x
                    downY = y
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                val wasDragging = dragging
                dragging = false
                activePointerId = -1
                if (held) {
                    held = false
                    onHold?.invoke(false)
                }
                if (event.actionMasked == MotionEvent.ACTION_UP && wasDragging) {
                    startFling()
                }
                velocityTracker?.clear()
            }
        }
        return true
    }

    override fun onDetachedFromWindow() {
        cancelFling()
        velocityTracker?.recycle()
        velocityTracker = null
        super.onDetachedFromWindow()
    }

    /** Inertia decay after a pan release (fling). */
    private fun startFling() {
        val tracker = velocityTracker ?: return
        tracker.computeCurrentVelocity(1000)
        var vx = tracker.xVelocity
        var vy = tracker.yVelocity
        val minVel = ViewConfiguration.get(context).scaledMinimumFlingVelocity.toFloat()
        if (abs(vx) < minVel) vx = 0f
        if (abs(vy) < minVel) vy = 0f
        if (vx == 0f && vy == 0f) return
        if (currentScale <= fitScale * 1.01f) return
        // This clears the velocities, so it comes first.
        cancelFling()
        flingVelX = vx
        flingVelY = vy
        flingLastNs = System.nanoTime()
        val step = object : Runnable {
            override fun run() {
                val now = System.nanoTime()
                val dt = ((now - flingLastNs) / 1e9).toFloat().coerceIn(0f, 0.05f)
                flingLastNs = now
                if (dt <= 0f) {
                    postOnAnimation(this)
                    return
                }
                val before = FloatArray(9).also { matrix.getValues(it) }
                matrix.postTranslate(flingVelX * dt, flingVelY * dt)
                clampPan()
                val after = FloatArray(9).also { matrix.getValues(it) }
                // Hitting a pan edge kills that velocity component.
                if (after[Matrix.MTRANS_X] == before[Matrix.MTRANS_X]) flingVelX = 0f
                if (after[Matrix.MTRANS_Y] == before[Matrix.MTRANS_Y]) flingVelY = 0f
                val decay = exp(-3.0f * dt)
                flingVelX *= decay
                flingVelY *= decay
                imageMatrix = matrix
                if (abs(flingVelX) > 8f || abs(flingVelY) > 8f) {
                    postOnAnimation(this)
                } else {
                    flingRunnable = null
                }
            }
        }
        flingRunnable = step
        postOnAnimation(step)
    }

    private fun cancelFling() {
        flingRunnable?.let { removeCallbacks(it) }
        flingRunnable = null
        flingVelX = 0f
        flingVelY = 0f
    }

    private fun fitAndCenter() {
        val drawable = drawable ?: return
        val iw = drawable.intrinsicWidth.toFloat()
        val ih = drawable.intrinsicHeight.toFloat()
        if (iw <= 0f || ih <= 0f || width == 0 || height == 0) return
        fitScale = min(width / iw, height / ih)
        currentScale = fitScale
        matrix.reset()
        matrix.postScale(fitScale, fitScale, 0f, 0f)
        matrix.postTranslate((width - iw * fitScale) / 2f, (height - ih * fitScale) / 2f)
        needsFit = false
        imageMatrix = matrix
    }

    private fun clampPan() {
        val drawable = drawable ?: return
        rect.set(0f, 0f, drawable.intrinsicWidth.toFloat(), drawable.intrinsicHeight.toFloat())
        matrix.mapRect(rect)
        var dx = 0f
        var dy = 0f
        dx = when {
            rect.width() <= width.toFloat() -> (width - rect.width()) / 2f - rect.left
            rect.left > 0f -> -rect.left
            rect.right < width.toFloat() -> width.toFloat() - rect.right
            else -> 0f
        }
        dy = when {
            rect.height() <= height.toFloat() -> (height - rect.height()) / 2f - rect.top
            rect.top > 0f -> -rect.top
            rect.bottom < height.toFloat() -> height.toFloat() - rect.bottom
            else -> 0f
        }
        if (dx != 0f || dy != 0f) matrix.postTranslate(dx, dy)
    }

    private fun touchSlopPx(): Float {
        return max(1f, ViewConfiguration.get(context).scaledTouchSlop.toFloat())
    }

    companion object {
        const val MAX_ZOOM = 8f

        /** Slider (0..1000) -> zoom multiple (1..MAX_ZOOM), log scale. */
        fun sliderToMultiple(progress: Int): Float =
            exp(ln(MAX_ZOOM) * (progress.coerceIn(0, 1000) / 1000f))

        /** Zoom multiple -> slider (0..1000). */
        fun multipleToSlider(multiple: Float): Int =
            (1000f * ln(multiple.coerceIn(1f, MAX_ZOOM)) / ln(MAX_ZOOM)).toInt()
    }
}
