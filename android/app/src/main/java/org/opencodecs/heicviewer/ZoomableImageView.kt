package org.opencodecs.heicviewer

import android.content.Context
import android.graphics.Matrix
import android.graphics.RectF
import android.util.AttributeSet
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.widget.ImageView
import kotlin.math.max
import kotlin.math.min

/**
 * Full-screen photo surface with pinch zoom, one-finger pan while
 * zoomed, double-tap zoom/reset, and button-driven zoom via
 * [zoomBy]/[resetZoom].  Zoom is clamped so the photo cannot be scaled
 * below its fit-to-screen size or past 8× fit, and panning is clamped
 * so the photo edges stay reachable.
 */
class ZoomableImageView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : ImageView(context, attrs) {

    private val matrix = Matrix()
    private val rect = RectF()

    private var fitScale = 1f
    private var currentScale = 1f
    private var needsFit = true

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                zoomBy(detector.scaleFactor, detector.focusX, detector.focusY)
                return true
            }
        },
    )

    private val gestureDetector = GestureDetector(
        context,
        object : GestureDetector.SimpleOnGestureListener() {
            override fun onDoubleTap(e: MotionEvent): Boolean {
                if (currentScale > fitScale * 1.01f) {
                    resetZoom()
                } else {
                    zoomBy(2.5f, e.x, e.y)
                }
                return true
            }
        },
    )

    private var downX = 0f
    private var downY = 0f
    private var panX = 0f
    private var panY = 0f
    private var dragging = false

    init {
        scaleType = ScaleType.MATRIX
        isClickable = true
    }

    /** New bitmap: refit to the view on the next layout pass. */
    fun setPhoto(bitmap: android.graphics.Bitmap?) {
        setImageBitmap(bitmap)
        needsFit = true
        if (width > 0 && height > 0) fitAndCenter()
    }

    fun resetZoom() {
        fitAndCenter()
    }

    /** Button zoom: [factor] > 1 zooms in, < 1 zooms out, around the view center. */
    fun zoomBy(factor: Float) {
        zoomBy(factor, width / 2f, height / 2f)
    }

    fun zoomBy(factor: Float, focusX: Float, focusY: Float) {
        val drawable = drawable ?: return
        if (drawable.intrinsicWidth <= 0 || width == 0) return
        if (needsFit) fitAndCenter()
        val target = (currentScale * factor).coerceIn(fitScale, fitScale * MAX_ZOOM)
        val effective = target / currentScale
        if (effective == 1f) return
        matrix.postScale(effective, effective, focusX, focusY)
        currentScale = target
        clampPan()
        imageMatrix = matrix
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (needsFit) {
            fitAndCenter()
        } else {
            clampPan()
            imageMatrix = matrix
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(event)
        gestureDetector.onTouchEvent(event)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                panX = 0f
                panY = 0f
                dragging = false
            }
            MotionEvent.ACTION_MOVE -> {
                if (scaleDetector.isInProgress) return true
                panX = event.x - downX
                panY = event.y - downY
                if (currentScale > fitScale * 1.01f &&
                    (kotlin.math.abs(panX) > touchSlopPx() || kotlin.math.abs(panY) > touchSlopPx())
                ) {
                    dragging = true
                }
                if (dragging) {
                    matrix.postTranslate(panX, panY)
                    clampPan()
                    imageMatrix = matrix
                    downX = event.x
                    downY = event.y
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> dragging = false
        }
        return true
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
        return max(1f, android.view.ViewConfiguration.get(context).scaledTouchSlop.toFloat())
    }

    private companion object {
        const val MAX_ZOOM = 8f
    }
}
