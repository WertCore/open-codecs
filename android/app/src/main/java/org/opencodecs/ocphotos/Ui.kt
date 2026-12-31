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
     * Dark Liquid Glass used over the always-black photo/video canvas:
     * a top-to-bottom specular gradient (white 24% -> 10%) with a bright
     * 1dp rim, independent of the system light/dark theme.  The viewer
     * and editor are always dark so their icons stay white.
     */
    fun glassDark(context: Context, radiusDp: Float): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(context, radiusDp.toInt()).toFloat()
            orientation = GradientDrawable.Orientation.TOP_BOTTOM
            colors = intArrayOf(0x40FFFFFF, 0x1FFFFFFF)
            setStroke(dp(context, 1).coerceAtLeast(1), 0x4DFFFFFF)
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
    const val CHEVRON_LEFT = 20
    const val SPEAKER = 21
    const val SPEAKER_MUTE = 22
    const val VIDEO = 23
    const val AUDIO_MIX = 24
    const val MENU = 25
    const val MOTION = 26

    fun draw(canvas: android.graphics.Canvas, which: Int, color: Int, filled: Boolean = true) {
        val w = canvas.width.toFloat()
        val h = canvas.height.toFloat()
        val s = minOf(w, h)
        val ox = (w - s) / 2f
        val oy = (h - s) / 2f
        val paint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            this.color = color
            style = if (filled && which != SHARE && which != INFO && which != TRASH &&
                which != SPEAKER && which != SPEAKER_MUTE && which != AUDIO_MIX &&
                which != CHEVRON_RIGHT && which != CHEVRON_LEFT && which != CHECK &&
                which != CLOSE && which != FILTERS
            ) android.graphics.Paint.Style.FILL else android.graphics.Paint.Style.STROKE
            strokeWidth = s * 0.115f
            strokeCap = android.graphics.Paint.Cap.ROUND
            strokeJoin = android.graphics.Paint.Join.ROUND
        }
        val stroke = android.graphics.Paint(paint).apply {
            style = android.graphics.Paint.Style.STROKE
        }
        val fill = android.graphics.Paint(paint).apply {
            style = android.graphics.Paint.Style.FILL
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
                    moveTo(x(0.50f), y(0.86f))
                    cubicTo(x(0.08f), y(0.58f), x(0.06f), y(0.18f), x(0.30f), y(0.18f))
                    cubicTo(x(0.42f), y(0.18f), x(0.50f), y(0.30f), x(0.50f), y(0.30f))
                    cubicTo(x(0.50f), y(0.30f), x(0.58f), y(0.18f), x(0.70f), y(0.18f))
                    cubicTo(x(0.94f), y(0.18f), x(0.92f), y(0.58f), x(0.50f), y(0.86f))
                    close()
                }
                if (filled) canvas.drawPath(path, fill) else {
                    canvas.drawPath(path, stroke.apply { strokeWidth = s * 0.095f })
                }
            }
            CHECK -> {
                val path = android.graphics.Path().apply {
                    moveTo(x(0.20f), y(0.52f))
                    lineTo(x(0.42f), y(0.74f))
                    lineTo(x(0.80f), y(0.28f))
                }
                canvas.drawPath(path, stroke)
            }
            CLOSE -> {
                canvas.drawLine(x(0.26f), y(0.26f), x(0.74f), y(0.74f), stroke)
                canvas.drawLine(x(0.74f), y(0.26f), x(0.26f), y(0.74f), stroke)
            }
            MORE -> {
                for (i in 0..2) {
                    canvas.drawCircle(x(0.24f + i * 0.26f), y(0.50f), u(0.068f), fill)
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
                    moveTo(x(0.40f), y(0.24f))
                    lineTo(x(0.66f), y(0.50f))
                    lineTo(x(0.40f), y(0.76f))
                }
                canvas.drawPath(path, stroke)
            }
            CHEVRON_LEFT -> {
                val path = android.graphics.Path().apply {
                    moveTo(x(0.60f), y(0.24f))
                    lineTo(x(0.34f), y(0.50f))
                    lineTo(x(0.60f), y(0.76f))
                }
                canvas.drawPath(path, stroke)
            }
            SHARE -> {
                // SF Symbol square.and.arrow.up: arrow rising out of an open tray.
                canvas.drawLine(x(0.50f), y(0.60f), x(0.50f), y(0.14f), stroke)
                val head = android.graphics.Path().apply {
                    moveTo(x(0.33f), y(0.30f))
                    lineTo(x(0.50f), y(0.13f))
                    lineTo(x(0.67f), y(0.30f))
                }
                canvas.drawPath(head, stroke)
                val tray = android.graphics.Path().apply {
                    moveTo(x(0.24f), y(0.42f))
                    lineTo(x(0.24f), y(0.82f))
                    lineTo(x(0.76f), y(0.82f))
                    lineTo(x(0.76f), y(0.42f))
                }
                canvas.drawPath(tray, stroke)
            }
            INFO -> {
                // SF Symbol info.circle: ring, dot and stem.
                canvas.drawCircle(x(0.50f), y(0.50f), u(0.33f), stroke)
                canvas.drawCircle(x(0.50f), y(0.32f), u(0.058f), fill)
                canvas.drawLine(x(0.50f), y(0.45f), x(0.50f), y(0.68f), stroke)
            }
            TRASH -> {
                // SF Symbol trash: lid, handle, tapered can with two ribs.
                canvas.drawLine(x(0.18f), y(0.27f), x(0.82f), y(0.27f), stroke)
                val handle = android.graphics.Path().apply {
                    moveTo(x(0.38f), y(0.27f))
                    lineTo(x(0.38f), y(0.18f))
                    lineTo(x(0.62f), y(0.18f))
                    lineTo(x(0.62f), y(0.27f))
                }
                canvas.drawPath(handle, stroke)
                val body = android.graphics.Path().apply {
                    moveTo(x(0.27f), y(0.32f))
                    lineTo(x(0.33f), y(0.84f))
                    lineTo(x(0.67f), y(0.84f))
                    lineTo(x(0.73f), y(0.32f))
                }
                canvas.drawPath(body, stroke)
                canvas.drawLine(x(0.43f), y(0.42f), x(0.43f), y(0.74f), stroke)
                canvas.drawLine(x(0.57f), y(0.42f), x(0.57f), y(0.74f), stroke)
            }
            PLAY -> {
                val path = android.graphics.Path().apply {
                    moveTo(x(0.32f), y(0.19f))
                    lineTo(x(0.80f), y(0.50f))
                    lineTo(x(0.32f), y(0.81f))
                    close()
                }
                canvas.drawPath(path, fill)
            }
            PAUSE -> {
                canvas.drawRoundRect(
                    android.graphics.RectF(x(0.28f), y(0.20f), x(0.44f), y(0.80f)),
                    u(0.05f), u(0.05f), fill,
                )
                canvas.drawRoundRect(
                    android.graphics.RectF(x(0.56f), y(0.20f), x(0.72f), y(0.80f)),
                    u(0.05f), u(0.05f), fill,
                )
            }
            SPEAKER -> {
                // SF Symbol speaker.wave.2.fill: cone plus two arcs.
                val cone = android.graphics.Path().apply {
                    moveTo(x(0.14f), y(0.39f))
                    lineTo(x(0.30f), y(0.39f))
                    lineTo(x(0.50f), y(0.22f))
                    lineTo(x(0.50f), y(0.78f))
                    lineTo(x(0.30f), y(0.61f))
                    lineTo(x(0.14f), y(0.61f))
                    close()
                }
                canvas.drawPath(cone, fill)
                val arc = android.graphics.RectF(x(0.46f), y(0.30f), x(0.78f), y(0.70f))
                canvas.drawArc(arc, -50f, 100f, false, stroke.apply { strokeWidth = s * 0.085f })
                val arc2 = android.graphics.RectF(x(0.44f), y(0.16f), x(0.96f), y(0.84f))
                canvas.drawArc(arc2, -48f, 96f, false, stroke)
            }
            SPEAKER_MUTE -> {
                // SF Symbol speaker.slash.fill.
                val cone = android.graphics.Path().apply {
                    moveTo(x(0.13f), y(0.39f))
                    lineTo(x(0.29f), y(0.39f))
                    lineTo(x(0.49f), y(0.22f))
                    lineTo(x(0.49f), y(0.78f))
                    lineTo(x(0.29f), y(0.61f))
                    lineTo(x(0.13f), y(0.61f))
                    close()
                }
                canvas.drawPath(cone, fill)
                canvas.drawLine(x(0.58f), y(0.36f), x(0.86f), y(0.64f), stroke)
                canvas.drawLine(x(0.86f), y(0.36f), x(0.58f), y(0.64f), stroke)
            }
            VIDEO -> {
                // SF Symbol video.fill: rounded body + lens wedge.
                canvas.drawRoundRect(
                    android.graphics.RectF(x(0.10f), y(0.28f), x(0.64f), y(0.72f)),
                    u(0.09f), u(0.09f), fill,
                )
                val lens = android.graphics.Path().apply {
                    moveTo(x(0.66f), y(0.44f))
                    lineTo(x(0.90f), y(0.30f))
                    lineTo(x(0.90f), y(0.70f))
                    lineTo(x(0.66f), y(0.56f))
                    close()
                }
                canvas.drawPath(lens, fill)
            }
            AUDIO_MIX -> {
                // SF Symbol waveform: five rounded bars of varied height.
                val heights = floatArrayOf(0.28f, 0.56f, 0.80f, 0.50f, 0.30f)
                for (i in heights.indices) {
                    val cx = 0.16f + i * 0.17f
                    val hh = heights[i] * 0.42f
                    canvas.drawRoundRect(
                        android.graphics.RectF(
                            x(cx - 0.055f), y(0.5f - hh), x(cx + 0.055f), y(0.5f + hh),
                        ),
                        u(0.055f), u(0.055f), fill,
                    )
                }
            }
            MENU -> {
                // iOS-style header menu: three horizontal rails.
                val lines = android.graphics.Paint(stroke).apply { strokeWidth = s * 0.09f }
                canvas.drawLine(x(0.18f), y(0.30f), x(0.82f), y(0.30f), lines)
                canvas.drawLine(x(0.18f), y(0.50f), x(0.82f), y(0.50f), lines)
                canvas.drawLine(x(0.18f), y(0.70f), x(0.82f), y(0.70f), lines)
            }
            EDIT -> {
                // SF Symbol slider.horizontal.3: three rails with white knobs.
                canvas.drawLine(x(0.12f), y(0.28f), x(0.88f), y(0.28f), stroke)
                canvas.drawLine(x(0.12f), y(0.50f), x(0.88f), y(0.50f), stroke)
                canvas.drawLine(x(0.12f), y(0.72f), x(0.88f), y(0.72f), stroke)
                canvas.drawCircle(x(0.34f), y(0.28f), u(0.095f), fill)
                canvas.drawCircle(x(0.64f), y(0.50f), u(0.095f), fill)
                canvas.drawCircle(x(0.42f), y(0.72f), u(0.095f), fill)
            }
            ADJUST -> {
                // Dial with a needle (the Photos Adjust tool symbol).
                val dial = android.graphics.Paint(stroke).apply { strokeWidth = s * 0.10f }
                canvas.drawCircle(x(0.50f), y(0.50f), u(0.32f), dial)
                canvas.drawLine(x(0.50f), y(0.50f), x(0.68f), y(0.32f), dial)
                canvas.drawCircle(x(0.50f), y(0.50f), u(0.07f), fill)
            }
            FILTERS -> {
                // Three overlapping circles (the Photos Filters symbol).
                val rings = android.graphics.Paint(stroke).apply { strokeWidth = s * 0.085f }
                canvas.drawCircle(x(0.38f), y(0.39f), u(0.215f), rings)
                canvas.drawCircle(x(0.62f), y(0.39f), u(0.215f), rings)
                canvas.drawCircle(x(0.50f), y(0.62f), u(0.215f), rings)
            }
            CROP -> {
                // SF Symbol crop: two overlapping corner brackets.
                val cropPaint = android.graphics.Paint(stroke).apply { strokeWidth = s * 0.10f }
                val first = android.graphics.Path().apply {
                    moveTo(x(0.30f), y(0.10f))
                    lineTo(x(0.30f), y(0.70f))
                    lineTo(x(0.90f), y(0.70f))
                }
                val second = android.graphics.Path().apply {
                    moveTo(x(0.10f), y(0.30f))
                    lineTo(x(0.70f), y(0.30f))
                    lineTo(x(0.70f), y(0.90f))
                }
                canvas.drawPath(first, cropPaint)
                canvas.drawPath(second, cropPaint)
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

    /** A dark edge, for glyphs right on a photo. */
    var shadow: Boolean = false
        set(value) {
            field = value
            invalidate()
        }

    override fun onDraw(canvas: android.graphics.Canvas) {
        super.onDraw(canvas)
        Glyphs.draw(canvas, which, color, filled)
    }
}

/**
 * iPhone-Photos-style playback scrubber: a thin translucent track, a white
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
        val h = (40 * density).toInt().coerceAtLeast(suggestedMinimumHeight)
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
