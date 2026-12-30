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
    val accent: Int = 0xFF007AFF.toInt()
    val favorite: Int = 0xFFFF3B30.toInt()

    fun isNight(context: Context): Boolean =
        (context.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES

    fun background(context: Context): Int = if (isNight(context)) Color.BLACK else Color.WHITE
    fun bar(context: Context): Int = if (isNight(context)) 0xFF1C1C1E.toInt() else 0xFFF9F9F9.toInt()
    fun cellPlaceholder(context: Context): Int =
        if (isNight(context)) 0xFF1C1C1E.toInt() else 0xFFE5E5EA.toInt()
    fun text(context: Context): Int = if (isNight(context)) Color.WHITE else Color.BLACK
    fun subtext(context: Context): Int = 0xFF8E8E93.toInt()
    fun separator(context: Context): Int =
        if (isNight(context)) 0xFF38383A.toInt() else 0xFFC6C6C8.toInt()
    fun pillTrack(context: Context): Int =
        if (isNight(context)) 0xFF2C2C2E.toInt() else 0xFFE9E9EB.toInt()

    fun dp(context: Context, value: Int): Int =
        (value * context.resources.displayMetrics.density).toInt()

    /** iOS-like spring: quick, slightly overshooting ease-out. */
    fun spring(): android.view.animation.Interpolator =
        android.view.animation.PathInterpolator(0.2f, 0.9f, 0.25f, 1f)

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

    /** Fill of the selected pill inside a segmented control. */
    fun indicatorFill(context: Context): Int =
        if (isNight(context)) 0xFF48484A.toInt() else Color.WHITE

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
 * Framework-drawn glyphs (Canvas paths) for every icon in the gallery
 * and viewer.  Unicode symbol characters (◉ ▦ ⌕ ♥ …) render as tofu
 * boxes or mojibake on many devices, so icons are drawn instead.
 */
object Glyphs {
    const val LIBRARY = 0
    const val COLLECTIONS = 1
    const val SEARCH = 2
    const val HEART = 3
    const val CHECK = 4
    const val CLOSE = 5
    const val MORE = 6
    const val PIN = 7
    const val CHEVRON_RIGHT = 8
    const val SHARE = 9
    const val INFO = 10
    const val TRASH = 11
    const val PLAY = 12
    const val EDIT = 13
    const val ADJUST = 14
    const val FILTERS = 15
    const val CROP = 16
    const val ROTATE_LEFT = 17
    const val FLIP = 18
    const val PAUSE = 19

    fun draw(canvas: android.graphics.Canvas, which: Int, color: Int, filled: Boolean = true) {
        val w = canvas.width.toFloat()
        val h = canvas.height.toFloat()
        val s = minOf(w, h)
        val ox = (w - s) / 2f
        val oy = (h - s) / 2f
        val paint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            this.color = color
            style = if (filled) android.graphics.Paint.Style.FILL else android.graphics.Paint.Style.STROKE
            strokeWidth = s * 0.09f
            strokeCap = android.graphics.Paint.Cap.ROUND
            strokeJoin = android.graphics.Paint.Join.ROUND
        }
        fun u(v: Float) = v * s
        fun x(v: Float) = ox + u(v)
        fun y(v: Float) = oy + u(v)
        when (which) {
            LIBRARY -> {
                // Photo stack: rounded frame outline with a sun + hill.
                val r = android.graphics.RectF(x(0.14f), y(0.20f), x(0.86f), y(0.80f))
                canvas.drawRoundRect(r, u(0.10f), u(0.10f), paint.apply {
                    style = android.graphics.Paint.Style.STROKE
                })
                val fill = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
                    this.color = paint.color
                    style = android.graphics.Paint.Style.FILL
                }
                canvas.drawCircle(x(0.36f), y(0.40f), u(0.06f), fill)
                val hill = android.graphics.Path().apply {
                    moveTo(x(0.24f), y(0.66f))
                    lineTo(x(0.42f), y(0.50f))
                    lineTo(x(0.56f), y(0.63f))
                    lineTo(x(0.66f), y(0.54f))
                    lineTo(x(0.78f), y(0.66f))
                }
                canvas.drawPath(hill, paint)
            }
            COLLECTIONS -> {
                // Four rounded squares (collection grid).
                val cell = u(0.28f)
                val gap = u(0.10f)
                val r = u(0.07f)
                for (cx in 0..1) for (cy in 0..1) {
                    val left = x(0.16f) + cx * (cell + gap)
                    val top = y(0.16f) + cy * (cell + gap)
                    canvas.drawRoundRect(
                        android.graphics.RectF(left, top, left + cell, top + cell), r, r, paint,
                    )
                }
            }
            SEARCH -> {
                canvas.drawCircle(x(0.42f), y(0.42f), u(0.24f), paint.apply {
                    style = android.graphics.Paint.Style.STROKE
                })
                canvas.drawLine(x(0.60f), y(0.60f), x(0.82f), y(0.82f), paint)
            }
            HEART -> {
                val path = android.graphics.Path().apply {
                    moveTo(x(0.50f), y(0.84f))
                    cubicTo(x(0.10f), y(0.56f), x(0.10f), y(0.20f), x(0.32f), y(0.20f))
                    cubicTo(x(0.44f), y(0.20f), x(0.50f), y(0.32f), x(0.50f), y(0.32f))
                    cubicTo(x(0.50f), y(0.32f), x(0.56f), y(0.20f), x(0.68f), y(0.20f))
                    cubicTo(x(0.90f), y(0.20f), x(0.90f), y(0.56f), x(0.50f), y(0.84f))
                    close()
                }
                if (filled) canvas.drawPath(path, paint) else canvas.drawPath(path, paint)
            }
            CHECK -> {
                val path = android.graphics.Path().apply {
                    moveTo(x(0.22f), y(0.52f))
                    lineTo(x(0.42f), y(0.72f))
                    lineTo(x(0.78f), y(0.30f))
                }
                canvas.drawPath(path, paint.apply { style = android.graphics.Paint.Style.STROKE })
            }
            CLOSE -> {
                canvas.drawLine(x(0.28f), y(0.28f), x(0.72f), y(0.72f), paint)
                canvas.drawLine(x(0.72f), y(0.28f), x(0.28f), y(0.72f), paint)
            }
            MORE -> {
                for (i in 0..2) {
                    canvas.drawCircle(x(0.28f + i * 0.22f), y(0.50f), u(0.055f), paint)
                }
            }
            PIN -> {
                val path = android.graphics.Path().apply {
                    moveTo(x(0.30f), y(0.20f))
                    lineTo(x(0.70f), y(0.20f))
                    lineTo(x(0.64f), y(0.46f))
                    lineTo(x(0.80f), y(0.62f))
                    lineTo(x(0.20f), y(0.62f))
                    lineTo(x(0.36f), y(0.46f))
                    close()
                }
                canvas.drawPath(path, paint)
                canvas.drawLine(x(0.50f), y(0.62f), x(0.50f), y(0.84f), paint)
            }
            CHEVRON_RIGHT -> {
                val path = android.graphics.Path().apply {
                    moveTo(x(0.38f), y(0.24f))
                    lineTo(x(0.66f), y(0.50f))
                    lineTo(x(0.38f), y(0.76f))
                }
                canvas.drawPath(path, paint.apply { style = android.graphics.Paint.Style.STROKE })
            }
            SHARE -> {
                // Upward arrow out of a tray.
                val stroke = android.graphics.Paint(paint).apply {
                    style = android.graphics.Paint.Style.STROKE
                }
                canvas.drawLine(x(0.50f), y(0.62f), x(0.50f), y(0.18f), stroke)
                canvas.drawLine(x(0.50f), y(0.18f), x(0.34f), y(0.34f), stroke)
                canvas.drawLine(x(0.50f), y(0.18f), x(0.66f), y(0.34f), stroke)
                val tray = android.graphics.Path().apply {
                    moveTo(x(0.22f), y(0.44f))
                    lineTo(x(0.22f), y(0.80f))
                    lineTo(x(0.78f), y(0.80f))
                    lineTo(x(0.78f), y(0.44f))
                }
                canvas.drawPath(tray, stroke)
            }
            INFO -> {
                // Circled "i".
                val stroke = android.graphics.Paint(paint).apply {
                    style = android.graphics.Paint.Style.STROKE
                }
                canvas.drawCircle(x(0.50f), y(0.50f), u(0.30f), stroke)
                canvas.drawCircle(x(0.50f), y(0.32f), u(0.045f), paint)
                canvas.drawLine(x(0.50f), y(0.44f), x(0.50f), y(0.68f), stroke)
            }
            TRASH -> {
                val stroke = android.graphics.Paint(paint).apply {
                    style = android.graphics.Paint.Style.STROKE
                }
                canvas.drawLine(x(0.22f), y(0.28f), x(0.78f), y(0.28f), stroke)
                canvas.drawLine(x(0.40f), y(0.20f), x(0.60f), y(0.20f), stroke)
                val body = android.graphics.Path().apply {
                    moveTo(x(0.28f), y(0.32f))
                    lineTo(x(0.34f), y(0.82f))
                    lineTo(x(0.66f), y(0.82f))
                    lineTo(x(0.72f), y(0.32f))
                }
                canvas.drawPath(body, stroke)
                canvas.drawLine(x(0.44f), y(0.42f), x(0.44f), y(0.72f), stroke)
                canvas.drawLine(x(0.56f), y(0.42f), x(0.56f), y(0.72f), stroke)
            }
            PLAY -> {
                val path = android.graphics.Path().apply {
                    moveTo(x(0.34f), y(0.22f))
                    lineTo(x(0.78f), y(0.50f))
                    lineTo(x(0.34f), y(0.78f))
                    close()
                }
                canvas.drawPath(path, paint)
            }
            PAUSE -> {
                canvas.drawRect(x(0.30f), y(0.22f), x(0.46f), y(0.78f), paint)
                canvas.drawRect(x(0.54f), y(0.22f), x(0.70f), y(0.78f), paint)
            }
            EDIT -> {
                // Adjustments sliders (the iOS Photos edit symbol).
                val stroke = android.graphics.Paint(paint).apply {
                    style = android.graphics.Paint.Style.STROKE
                }
                canvas.drawLine(x(0.16f), y(0.30f), x(0.84f), y(0.30f), stroke)
                canvas.drawLine(x(0.16f), y(0.50f), x(0.84f), y(0.50f), stroke)
                canvas.drawLine(x(0.16f), y(0.70f), x(0.84f), y(0.70f), stroke)
                canvas.drawCircle(x(0.34f), y(0.30f), u(0.08f), paint)
                canvas.drawCircle(x(0.66f), y(0.50f), u(0.08f), paint)
                canvas.drawCircle(x(0.42f), y(0.70f), u(0.08f), paint)
            }
            ADJUST -> {
                // Dial with a needle (the Photos Adjust tool symbol).
                val stroke = android.graphics.Paint(paint).apply {
                    style = android.graphics.Paint.Style.STROKE
                }
                canvas.drawCircle(x(0.50f), y(0.50f), u(0.31f), stroke)
                canvas.drawLine(x(0.50f), y(0.50f), x(0.67f), y(0.33f), stroke)
                canvas.drawCircle(x(0.50f), y(0.50f), u(0.065f), paint)
            }
            FILTERS -> {
                // Three overlapping circles (the Photos Filters symbol).
                val stroke = android.graphics.Paint(paint).apply {
                    style = android.graphics.Paint.Style.STROKE
                    strokeWidth = s * 0.075f
                }
                canvas.drawCircle(x(0.38f), y(0.40f), u(0.21f), stroke)
                canvas.drawCircle(x(0.62f), y(0.40f), u(0.21f), stroke)
                canvas.drawCircle(x(0.50f), y(0.62f), u(0.21f), stroke)
            }
            CROP -> {
                // Crop corners (the Photos Crop tool symbol).
                val stroke = android.graphics.Paint(paint).apply {
                    style = android.graphics.Paint.Style.STROKE
                }
                val first = android.graphics.Path().apply {
                    moveTo(x(0.30f), y(0.12f))
                    lineTo(x(0.30f), y(0.70f))
                    lineTo(x(0.88f), y(0.70f))
                }
                val second = android.graphics.Path().apply {
                    moveTo(x(0.12f), y(0.30f))
                    lineTo(x(0.70f), y(0.30f))
                    lineTo(x(0.70f), y(0.88f))
                }
                canvas.drawPath(first, stroke)
                canvas.drawPath(second, stroke)
            }
            ROTATE_LEFT -> {
                // Counter-clockwise circular arrow.
                val stroke = android.graphics.Paint(paint).apply {
                    style = android.graphics.Paint.Style.STROKE
                }
                val cx = x(0.50f)
                val cy = y(0.50f)
                val rr = u(0.29f)
                val oval = android.graphics.RectF(cx - rr, cy - rr, cx + rr, cy + rr)
                canvas.drawArc(oval, -30f, -300f, false, stroke)
                val ang = Math.toRadians(-330.0)
                val ex = cx + rr * Math.cos(ang).toFloat()
                val ey = cy + rr * Math.sin(ang).toFloat()
                // Counter-clockwise tangent at the arc end.
                val tx = Math.sin(ang).toFloat()
                val ty = -Math.cos(ang).toFloat()
                val nx = -ty
                val ny = tx
                val h = u(0.11f)
                val head = android.graphics.Path().apply {
                    moveTo(ex + tx * h, ey + ty * h)
                    lineTo(ex - tx * h * 0.55f + nx * h * 0.85f, ey - ty * h * 0.55f + ny * h * 0.85f)
                    lineTo(ex - tx * h * 0.55f - nx * h * 0.85f, ey - ty * h * 0.55f - ny * h * 0.85f)
                    close()
                }
                canvas.drawPath(head, paint)
            }
            FLIP -> {
                // Mirror across a vertical axis.
                val stroke = android.graphics.Paint(paint).apply {
                    style = android.graphics.Paint.Style.STROKE
                }
                canvas.drawLine(x(0.50f), y(0.12f), x(0.50f), y(0.88f), stroke)
                val left = android.graphics.Path().apply {
                    moveTo(x(0.42f), y(0.30f))
                    lineTo(x(0.42f), y(0.70f))
                    lineTo(x(0.14f), y(0.50f))
                    close()
                }
                val right = android.graphics.Path().apply {
                    moveTo(x(0.58f), y(0.30f))
                    lineTo(x(0.58f), y(0.70f))
                    lineTo(x(0.86f), y(0.50f))
                    close()
                }
                canvas.drawPath(left, stroke)
                canvas.drawPath(right, stroke)
            }
        }
    }
}

/** A small icon view drawing one of the [Glyphs] paths. */
class GlyphView(context: android.content.Context, which: Int) : View(context) {
    var which: Int = which
        set(value) {
            field = value
            invalidate()
        }
    var color: Int = 0
        set(value) {
            field = value
            invalidate()
        }
    var filled: Boolean = true
        set(value) {
            field = value
            invalidate()
        }

    override fun onDraw(canvas: android.graphics.Canvas) {
        super.onDraw(canvas)
        Glyphs.draw(canvas, which, color, filled)
    }
}
