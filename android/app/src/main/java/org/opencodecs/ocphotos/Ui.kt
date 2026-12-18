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
     * targetSdk 35 enforces edge-to-edge on Android 15+: draw behind the
     * system bars and pad the content back with the real insets (review
     * finding #8).  Layouts call [padForBars] on their root.
     */
    fun edgeToEdge(activity: Activity) {
        activity.window.setDecorFitsSystemWindows(false)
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
            activity.window.decorView.systemUiVisibility = if (darkBackground) flags else
                flags or View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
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
