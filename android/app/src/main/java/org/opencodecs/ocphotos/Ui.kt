package org.opencodecs.ocphotos

import android.app.Activity
import android.content.Context
import android.content.res.Configuration
import android.graphics.Color
import android.graphics.Outline
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.view.View
import android.view.ViewGroup
import android.view.ViewOutlineProvider
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager

/**
 * Shared iPhone-Photos-style palette and small view helpers.
 * Light mode is a white canvas with iOS system grays; dark mode is
 * a black canvas so photos sit on near-black in both modes.
 */
object Ui {
    /** Dark enough for small text on white, and light enough for it on black. */
    fun accent(context: Context): Int = if (isNight(context)) 0xFF0A84FF.toInt() else 0xFF0066DB.toInt()
    val favorite: Int = 0xFFFF3B30.toInt()

    fun isNight(context: Context): Boolean =
        (context.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES

    fun background(context: Context): Int = if (isNight(context)) Color.BLACK else Color.WHITE
    fun bar(context: Context): Int = if (isNight(context)) 0xFF1C1C1E.toInt() else 0xFFF9F9F9.toInt()
    fun cellPlaceholder(context: Context): Int =
        if (isNight(context)) 0xFF1C1C1E.toInt() else 0xFFE5E5EA.toInt()
    fun text(context: Context): Int = if (isNight(context)) Color.WHITE else Color.BLACK
    fun subtext(context: Context): Int = if (isNight(context)) 0xFF98989F.toInt() else 0xFF6C6C70.toInt()
    fun separator(context: Context): Int =
        if (isNight(context)) 0xFF38383A.toInt() else 0xFFC6C6C8.toInt()
    fun pillTrack(context: Context): Int =
        if (isNight(context)) 0xFF2C2C2E.toInt() else 0xFFE9E9EB.toInt()

    fun dp(context: Context, value: Int): Int =
        (value * context.resources.displayMetrics.density).toInt()

    /** iOS-like spring: quick, slightly overshooting ease-out. */
    fun spring(): android.view.animation.Interpolator =
        android.view.animation.PathInterpolator(0.2f, 0.9f, 0.25f, 1f)

    /** False when the user has turned animations off for the device. */
    fun animationsOn(context: Context): Boolean = android.provider.Settings.Global.getFloat(
        context.contentResolver, android.provider.Settings.Global.ANIMATOR_DURATION_SCALE, 1f,
    ) > 0f

    /** iOS standard ease for crossfades and chrome. */
    fun ease(): android.view.animation.Interpolator =
        android.view.animation.PathInterpolator(0.25f, 0.1f, 0.25f, 1f)

    /** Press feedback: scale to 0.96 while held, spring back on release. */
    fun pressFeedback(view: View) {
        view.setOnTouchListener { v, event ->
            when (event.actionMasked) {
                android.view.MotionEvent.ACTION_DOWN ->
                    v.animate().scaleX(0.96f).scaleY(0.96f).setDuration(90).start()
                android.view.MotionEvent.ACTION_UP,
                android.view.MotionEvent.ACTION_CANCEL ->
                    v.animate().scaleX(1f).scaleY(1f).setDuration(220)
                        .setInterpolator(spring()).start()
            }
            false
        }
    }

    /** Crossfade [view]'s content in after it has been rebuilt. */
    fun crossfadeIn(view: View, duration: Long = 180) {
        view.alpha = 0f
        view.animate().alpha(1f).setDuration(duration).setInterpolator(ease()).start()
    }

    /**
     * iOS-style photo grid gap: cells sit in a 2dp lattice instead of
     * touching, so a dense library still reads as separate tiles.
     */
    fun gridGap(context: Context): Int = dp(context, 2)

    /** Solid rounded background. */
    fun rounded(context: Context, fill: Int, radiusDp: Float): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(context, radiusDp.toInt()).toFloat()
            setColor(fill)
        }

    /**
     * Liquid Glass surface: a translucent fill with a faint 1dp edge,
     * the framework approximation of iOS 26/27's floating glass bars
     * (a real backdrop blur needs drawing the content behind the bar,
     * which a plain Android view hierarchy cannot do cheaply).
     */
    fun glass(context: Context, radiusDp: Float): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(context, radiusDp.toInt()).toFloat()
            setColor(glassFill(context))
            setStroke(dp(context, 1).coerceAtLeast(1), glassStroke(context))
        }

    /** Milky translucent bar fill: white glass in light, near-black in dark. */
    fun glassFill(context: Context): Int =
        if (isNight(context)) 0xCC1C1C1E.toInt() else 0xCCFFFFFF.toInt()

    /** The hairline that separates glass from the content behind it. */
    fun glassStroke(context: Context): Int =
        if (isNight(context)) 0x2EFFFFFF else 0x14000000

    /** Translucent header material tinted over the blurred backdrop. */
    fun headerFill(context: Context): Int =
        if (isNight(context)) 0xB3000000.toInt() else 0xB3FFFFFF.toInt()

    /** Frosted pill fill layered over an already blurred backdrop. */
    fun frosted(context: Context, radiusDp: Float): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(context, radiusDp.toInt()).toFloat()
            setColor(if (isNight(context)) 0x4D000000.toInt() else 0x80FFFFFF.toInt())
            setStroke(dp(context, 1).coerceAtLeast(1), frostedStroke(context))
        }

    /** Hairline edge for frosted controls. */
    fun frostedStroke(context: Context): Int =
        if (isNight(context)) 0x4DFFFFFF.toInt() else 0x26000000

    /**
     * Dark glass for controls over a photo or video.  It is dark enough for white
     * icons to stand out from a white photo, and has a bright edge for a black one.
     */
    fun glassDark(context: Context, radiusDp: Float): GradientDrawable =
        darkSurface(context, radiusDp, intArrayOf(0xB3323236.toInt(), 0xB31C1C1E.toInt()))

    /** [glassDark] for text, which needs more calm behind it. */
    fun panelDark(context: Context, radiusDp: Float): GradientDrawable =
        darkSurface(context, radiusDp, intArrayOf(0xF02C2C2E.toInt(), 0xF01C1C1E.toInt()))

    private fun darkSurface(context: Context, radiusDp: Float, fill: IntArray): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(context, radiusDp.toInt()).toFloat()
            orientation = GradientDrawable.Orientation.TOP_BOTTOM
            colors = fill
            setStroke(dp(context, 1).coerceAtLeast(1), 0x4DFFFFFF)
        }

    /**
     * Sets a text size in sp that follows the font size of the device only up to
     * [maxScale], for texts in bars that cannot grow with them.
     */
    fun barTextSize(view: android.widget.TextView, sp: Float, maxScale: Float = 1.3f) {
        val resources = view.resources
        val scale = resources.configuration.fontScale.coerceAtMost(maxScale)
        view.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX, sp * scale * resources.displayMetrics.density)
    }

    /** Fill of the selected pill inside a segmented control. */
    fun indicatorFill(context: Context): Int =
        if (isNight(context)) 0x4DFFFFFF.toInt() else 0xCCFFFFFF.toInt()

    /** Selected segment pill with the same glass rim as the capsule. */
    fun indicatorPill(context: Context, radiusDp: Float): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(context, radiusDp.toInt()).toFloat()
            setColor(indicatorFill(context))
            setStroke(dp(context, 1).coerceAtLeast(1), frostedStroke(context))
        }

    /**
     * Draws the app background edge to edge behind translucent/transparent
     * system bars (the status bar with network/battery icons and the bottom
     * navigation bar), then pads content back with the real insets via
     * [padForBars].  Works on API 26+ (targetSdk 35 enforces this on 15+).
     */
    fun edgeToEdge(activity: Activity) {
        val window = activity.window
        if (Build.VERSION.SDK_INT >= 30) {
            window.setDecorFitsSystemWindows(false)
        } else {
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility =
                View.SYSTEM_UI_FLAG_LAYOUT_STABLE or
                    View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN or
                    View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
        }
        @Suppress("DEPRECATION")
        window.statusBarColor = Color.TRANSPARENT
        @Suppress("DEPRECATION")
        window.navigationBarColor = Color.TRANSPARENT
        if (Build.VERSION.SDK_INT >= 29) {
            // Do not paint an opaque scrim behind the transparent bars.
            window.isStatusBarContrastEnforced = false
            window.isNavigationBarContrastEnforced = false
        }
        if (Build.VERSION.SDK_INT >= 28) {
            window.attributes = window.attributes.apply {
                layoutInDisplayCutoutMode =
                    WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }
    }

    /** Pads [view] by the status/navigation bar insets once they arrive. */
    fun padForBars(view: View, padTop: Boolean = false, padBottom: Boolean = false) {
        val base = intArrayOf(view.paddingLeft, view.paddingTop, view.paddingRight, view.paddingBottom)
        view.setOnApplyWindowInsetsListener { v, insets ->
            if (Build.VERSION.SDK_INT >= 30) {
                val bars = insets.getInsets(
                    WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout(),
                )
                v.setPadding(
                    base[0] + bars.left,
                    base[1] + if (padTop) bars.top else 0,
                    base[2] + bars.right,
                    base[3] + if (padBottom) bars.bottom else 0,
                )
            } else {
                @Suppress("DEPRECATION")
                v.setPadding(
                    base[0] + insets.systemWindowInsetLeft,
                    base[1] + if (padTop) insets.systemWindowInsetTop else 0,
                    base[2] + insets.systemWindowInsetRight,
                    base[3] + if (padBottom) insets.systemWindowInsetBottom else 0,
                )
            }
            insets
        }
        view.requestApplyInsets()
    }

    /**
     * Light status/nav icons on dark surfaces, dark icons on light ones.
     * Safe to call before the content view is set: until the decor view is
     * attached there is no insets controller, so the call is a no-op and
     * the next invocation (after [android.app.Activity.setContentView])
     * applies the appearance.
     */
    @Suppress("DEPRECATION")
    fun systemBarIcons(activity: Activity, darkBackground: Boolean) {
        if (Build.VERSION.SDK_INT >= 30) {
            val controller = runCatching { activity.window.insetsController }.getOrNull() ?: return
            val appearance = if (darkBackground) 0 else
                WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                    WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
            controller.setSystemBarsAppearance(
                appearance,
                WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                    WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS,
            )
        } else {
            val flags = View.SYSTEM_UI_FLAG_LAYOUT_STABLE or
                View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN or
                View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
            val hidden = activity.window.decorView.systemUiVisibility and
                (View.SYSTEM_UI_FLAG_FULLSCREEN or
                    View.SYSTEM_UI_FLAG_HIDE_NAVIGATION or
                    View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY)
            activity.window.decorView.systemUiVisibility = if (darkBackground) flags or hidden else
                flags or hidden or View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR or
                    View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
        }
    }

    /**
     * Shows or hides every system bar (status bar + navigation bar) for an
     * immersive full-screen media view.  Hidden bars return transiently on
     * an edge swipe and auto-hide again; [systemBarIcons] should be called
     * after showing them so icon contrast matches the canvas.
     */
    fun setSystemBarsHidden(activity: Activity, hidden: Boolean, darkBackground: Boolean = true) {
        if (Build.VERSION.SDK_INT >= 30) {
            val controller = runCatching { activity.window.insetsController }.getOrNull() ?: return
            if (hidden) {
                controller.systemBarsBehavior =
                    WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
                controller.hide(WindowInsets.Type.systemBars())
            } else {
                controller.show(WindowInsets.Type.systemBars())
                systemBarIcons(activity, darkBackground)
            }
            return
        }
        val decor = activity.window.decorView
        val base = View.SYSTEM_UI_FLAG_LAYOUT_STABLE or
            View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN or
            View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
        @Suppress("DEPRECATION")
        decor.systemUiVisibility = if (hidden) {
            base or View.SYSTEM_UI_FLAG_FULLSCREEN or
                View.SYSTEM_UI_FLAG_HIDE_NAVIGATION or
                View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
        } else if (darkBackground) {
            base
        } else {
            base or View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
        }
    }
}

/** Clips the view to a rounded rectangle of [radiusDp]. */
fun View.roundClip(radiusDp: Float) {
    val radius = radiusDp * resources.displayMetrics.density
    outlineProvider = object : ViewOutlineProvider() {
        override fun getOutline(view: View, outline: Outline) {
            outline.setRoundRect(0, 0, view.width, view.height, radius)
        }
    }
    clipToOutline = true
}

/**
 * Playback scrubber: a thin translucent track, a white
 * played portion and a round white thumb.  Replaces the framework SeekBar
 * whose Material thumb and padded track do not match the iOS viewer.
 */
class IosScrubberView(context: android.content.Context) : View(context) {
    var max: Int = 0
        set(value) {
            field = value.coerceAtLeast(0)
            invalidate()
        }
    var progress: Int = 0
        set(value) {
            field = value.coerceIn(0, max)
            invalidate()
        }
    var onScrubStart: (() -> Unit)? = null
    var onScrub: ((Int) -> Unit)? = null
    var onScrubEnd: ((Int) -> Unit)? = null

    private val density = resources.displayMetrics.density
    private val trackPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x66FFFFFF
        style = android.graphics.Paint.Style.FILL
    }
    private val playedPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
        color = android.graphics.Color.WHITE
        style = android.graphics.Paint.Style.FILL
    }
    private val thumbPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
        color = android.graphics.Color.WHITE
        style = android.graphics.Paint.Style.FILL
    }
    private val thumbShadow = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x55000000
        style = android.graphics.Paint.Style.FILL
    }
    private var dragging = false

    init {
        isClickable = true
        contentDescription = context.getString(R.string.video_seek)
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val h = (48 * density).toInt().coerceAtLeast(suggestedMinimumHeight)
        setMeasuredDimension(w, resolveSize(h, heightMeasureSpec))
    }

    private fun fraction(): Float =
        if (max <= 0) 0f else (progress.toFloat() / max.toFloat()).coerceIn(0f, 1f)

    override fun onDraw(canvas: android.graphics.Canvas) {
        super.onDraw(canvas)
        val inset = 9f * density
        val left = inset
        val right = width - inset
        if (right <= left) return
        val cy = height / 2f
        val half = 2.25f * density
        canvas.drawRoundRect(android.graphics.RectF(left, cy - half, right, cy + half), half, half, trackPaint)
        val x = left + (right - left) * fraction()
        if (x > left) {
            canvas.drawRoundRect(android.graphics.RectF(left, cy - half, x, cy + half), half, half, playedPaint)
        }
        canvas.drawCircle(x, cy + 0.5f * density, 9f * density, thumbShadow)
        canvas.drawCircle(x, cy, 7.5f * density, thumbPaint)
    }

    private fun seekFromX(x: Float): Int {
        val inset = 9f * density
        val left = inset
        val right = width - inset
        if (right <= left) return progress
        val f = ((x - left) / (right - left)).coerceIn(0f, 1f)
        return (f * max).toInt().coerceIn(0, max)
    }

    override fun onTouchEvent(event: android.view.MotionEvent): Boolean {
        when (event.actionMasked) {
            android.view.MotionEvent.ACTION_DOWN -> {
                if (max <= 0) return false
                parent?.requestDisallowInterceptTouchEvent(true)
                dragging = true
                progress = seekFromX(event.x)
                onScrubStart?.invoke()
                onScrub?.invoke(progress)
                invalidate()
                return true
            }
            android.view.MotionEvent.ACTION_MOVE -> {
                if (!dragging) return false
                progress = seekFromX(event.x)
                onScrub?.invoke(progress)
                invalidate()
                return true
            }
            android.view.MotionEvent.ACTION_UP, android.view.MotionEvent.ACTION_CANCEL -> {
                if (!dragging) return false
                dragging = false
                // A cancelled touch ends the scrubbing as well.
                onScrubEnd?.invoke(progress)
                parent?.requestDisallowInterceptTouchEvent(false)
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    // A screen reader hears the position and moves it by a tenth.

    override fun onInitializeAccessibilityNodeInfo(info: android.view.accessibility.AccessibilityNodeInfo) {
        super.onInitializeAccessibilityNodeInfo(info)
        info.className = "android.widget.SeekBar"
        info.text = durationLabelOf(progress.toLong()).ifEmpty { "0:00" }
        info.addAction(android.view.accessibility.AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_FORWARD)
        info.addAction(android.view.accessibility.AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_BACKWARD)
    }

    override fun performAccessibilityAction(action: Int, arguments: android.os.Bundle?): Boolean {
        val step = (max / 10).coerceAtLeast(1)
        progress = when (action) {
            android.view.accessibility.AccessibilityNodeInfo.ACTION_SCROLL_FORWARD -> progress + step
            android.view.accessibility.AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD -> progress - step
            else -> return super.performAccessibilityAction(action, arguments)
        }
        onScrubStart?.invoke()
        onScrubEnd?.invoke(progress)
        return true
    }
}

/**
 * Takes the back gesture while there is something in the activity to go back
 * from.  At other times the system has it, and can show where it leads.
 */
class BackGate(private val activity: Activity, private val goBack: () -> Unit) {
    private var callback: Any? = null

    /** Before API 33, `onBackPressed` is called at any time. */
    var enabled: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            if (Build.VERSION.SDK_INT >= 33) update(value)
        }

    @android.annotation.TargetApi(33)
    private fun update(on: Boolean) {
        val dispatcher = activity.onBackInvokedDispatcher
        val known = callback as? android.window.OnBackInvokedCallback
            ?: android.window.OnBackInvokedCallback { goBack() }.also { callback = it }
        if (on) {
            dispatcher.registerOnBackInvokedCallback(android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT, known)
        } else {
            dispatcher.unregisterOnBackInvokedCallback(known)
        }
    }
}
