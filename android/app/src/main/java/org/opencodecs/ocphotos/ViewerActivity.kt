package org.opencodecs.ocphotos

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.app.WallpaperManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.widget.Button
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import org.opencodecs.ocphotos.editor.Adjustment
import org.opencodecs.ocphotos.editor.CropAspect
import org.opencodecs.ocphotos.editor.CropOverlayView
import org.opencodecs.ocphotos.editor.EditEngine
import org.opencodecs.ocphotos.editor.EditSliderView
import org.opencodecs.ocphotos.editor.EditState
import org.opencodecs.ocphotos.editor.EditTool
import org.opencodecs.ocphotos.editor.PhotoFilter
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Hand-rolled swipe pager (no ViewPager/AndroidX): keeps the
 * current page and its immediate neighbours attached, drags them
 * horizontally when the current photo is zoomed out, and supports
 * iPhone-Photos-style swipe-down-to-dismiss (current page follows
 * the finger down, scales slightly, background fades).  Once the
 * current photo is zoomed in, horizontal/vertical drags go to the
 * photo (pan) instead of the pager.
 */
class PagerLayout(context: Context) : FrameLayout(context) {

    var pageCount: Int = 0
    var currentItem: Int = 0
    var createPage: ((Int) -> View)? = null
    var destroyPage: ((Int, View) -> Unit)? = null
    var isCurrentZoomed: (() -> Boolean)? = null
    var onPageSelected: ((Int) -> Unit)? = null
    var onDismissGesture: (() -> Unit)? = null
    var onDismissProgress: ((Float) -> Unit)? = null

    private val pages = mutableMapOf<Int, View>()
    private var dragX = 0f
    private var dismissY = 0f
    private var downX = 0f
    private var downY = 0f
    private var mode = MODE_NONE
    private var animator: android.animation.ValueAnimator? = null
    private val touchSlop: Float =
        ViewConfiguration.get(context).scaledTouchSlop.toFloat()

    fun jumpTo(position: Int) {
        if (pageCount <= 0) return
        currentItem = position.coerceIn(0, pageCount - 1)
        dragX = 0f
        dismissY = 0f
        animator?.cancel()
        ensurePages()
        requestLayout()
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
    }

    /**
     * Tears down every attached page and its holder (used after a delete,
     * when every position shifts).  The caller then sets [pageCount] and
     * calls [ensurePages] to rebuild from scratch.
     */
    fun clearPages() {
        animator?.cancel()
        dragX = 0f
        dismissY = 0f
        for (pos in pages.keys.toList()) {
            val view = pages.remove(pos) ?: continue
            destroyPage?.invoke(pos, view)
            removeView(view)
        }
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (w > 0 && h > 0) ensurePages()
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        val w = width
        val h = height
        if (w == 0 || h == 0) return
        for ((pos, view) in pages) {
            val x = ((pos - currentItem) * w + dragX).toInt()
            val y = if (pos == currentItem) dismissY.toInt() else 0
            view.layout(x, y, x + w, y + h)
            view.alpha = if (pos == currentItem) 1f else (1f - abs(dragX) / w * 0.5f).coerceIn(0.5f, 1f)
            if (pos == currentItem) {
                val scale = 1f - (if (h > 0) dismissY / h * 0.25f else 0f).coerceIn(0f, 0.3f)
                view.scaleX = scale
                view.scaleY = scale
            } else {
                view.scaleX = 1f
                view.scaleY = 1f
            }
        }
    }

    override fun onInterceptTouchEvent(ev: MotionEvent): Boolean {
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = ev.x; downY = ev.y; mode = MODE_NONE
                animator?.cancel()
                return false
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                mode = MODE_NONE
                return false
            }
            MotionEvent.ACTION_MOVE -> {
                if (ev.pointerCount > 1) return false
                if (mode != MODE_NONE) return true
                if (isCurrentZoomed?.invoke() == true) return false
                val dx = ev.x - downX
                val dy = ev.y - downY
                if (abs(dx) > touchSlop && abs(dx) > 1.4f * abs(dy)) {
                    mode = MODE_PAGER
                    return true
                }
                if (dy > touchSlop && dy > 1.4f * abs(dx)) {
                    mode = MODE_DISMISS
                    return true
                }
                return false
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> mode = MODE_NONE
        }
        return false
    }

    override fun onTouchEvent(ev: MotionEvent): Boolean {
        when (ev.actionMasked) {
            MotionEvent.ACTION_MOVE -> {
                val dx = ev.x - downX
                val dy = ev.y - downY
                when (mode) {
                    MODE_PAGER -> {
                        var d = dx
                        if ((currentItem == 0 && d > 0) || (currentItem == pageCount - 1 && d < 0)) d *= 0.35f
                        dragX = d
                        requestLayout()
                    }
                    MODE_DISMISS -> {
                        dismissY = max(0f, dy)
                        onDismissProgress?.invoke(if (height > 0) dismissY / height else 0f)
                        requestLayout()
                    }
                    else -> return false
                }
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                settle()
                return mode != MODE_NONE
            }
            else -> return mode != MODE_NONE
        }
    }

    private fun settle() {
        val settleMode = mode
        mode = MODE_NONE
        animator?.cancel()
        if (settleMode == MODE_PAGER) {
            val w = width.toFloat()
            val targetPos = when {
                dragX < -w * 0.22f && currentItem < pageCount - 1 -> currentItem + 1
                dragX > w * 0.22f && currentItem > 0 -> currentItem - 1
                else -> currentItem
            }
            val targetDrag = when (targetPos) {
                currentItem + 1 -> -w
                currentItem - 1 -> w
                else -> 0f
            }
            val from = dragX
            animator = android.animation.ValueAnimator.ofFloat(from, targetDrag).apply {
                duration = 200
                interpolator = android.view.animation.DecelerateInterpolator()
                addUpdateListener { dragX = it.animatedValue as Float; requestLayout() }
                addListener(object : android.animation.AnimatorListenerAdapter() {
                    override fun onAnimationEnd(animation: android.animation.Animator) {
                        if (targetPos != currentItem) {
                            currentItem = targetPos
                            dragX = 0f
                            ensurePages()
                            requestLayout()
                            onPageSelected?.invoke(currentItem)
                        } else {
                            dragX = 0f
                            requestLayout()
                        }
                    }
                })
                start()
            }
        } else if (settleMode == MODE_DISMISS) {
            val shouldDismiss = dismissY > height * 0.28f
            val target = if (shouldDismiss) height.toFloat() else 0f
            val from = dismissY
            animator = android.animation.ValueAnimator.ofFloat(from, target).apply {
                duration = 200
                interpolator = android.view.animation.DecelerateInterpolator()
                addUpdateListener {
                    dismissY = it.animatedValue as Float
                    onDismissProgress?.invoke(if (height > 0) dismissY / height else 0f)
                    requestLayout()
                }
                addListener(object : android.animation.AnimatorListenerAdapter() {
                    override fun onAnimationEnd(animation: android.animation.Animator) {
                        if (shouldDismiss) onDismissGesture?.invoke()
                        else onDismissProgress?.invoke(0f)
                    }
                })
                start()
            }
        }
    }

    private companion object {
        const val MODE_NONE = 0
        const val MODE_PAGER = 1
        const val MODE_DISMISS = 2
    }
}

/**
 * Full-screen photo viewer (iPhone Photos-style chrome): swipe
 * pager between library photos, pinch/pan/double-tap zoom on the
 * current photo, tap toggles the chrome, swipe-down dismisses.
 * Bottom toolbar: Share, Favorite, Info, Delete, More (save copy,
 * wallpaper, slideshow).  Every image is decoded and encoded by the
 * project's own Rust codecs (oc-heif + oc-image via JNI); see
 * [ImageDecoder].
 */
class ViewerActivity : Activity() {

    private val native = HeicNative()
    private val playbackNative = PlaybackNative()
    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private lateinit var repository: PhotoRepository
    private lateinit var thumbLoader: ThumbLoader

    private lateinit var rootView: FrameLayout
    private lateinit var pager: PagerLayout
    private lateinit var topBar: LinearLayout
    private lateinit var bottomBar: LinearLayout
    /** Whole bottom stack (scrubber, filmstrip, toolbar capsules). */
    private lateinit var bottomChrome: LinearLayout
    private lateinit var videoControls: LinearLayout
    private lateinit var videoPlayPause: FrameLayout
    private lateinit var videoPlayGlyph: GlyphView
    private lateinit var videoSeekBar: IosScrubberView
    private lateinit var videoTime: TextView
    private lateinit var strip: HorizontalScrollView
    private lateinit var stripRow: LinearLayout
    private var stripLeadingDots: LinearLayout? = null
    private var stripTrailingDots: LinearLayout? = null
    private val stripThumbs = mutableListOf<FrameLayout>()
    /** Page whose video the bottom scrubber currently drives, or -1. */
    private var videoControlPage = -1
    /** True while the user is dragging the scrubber. */
    private var videoScrubbing = false
    private lateinit var locationView: TextView
    private lateinit var dateView: TextView
    private lateinit var statusView: TextView
    private lateinit var infoPanel: LinearLayout
    private lateinit var infoText: TextView
    private lateinit var favoriteButton: FrameLayout
    private lateinit var editButton: FrameLayout
    /** URI the top bar's location line currently belongs to. */
    private var lastLocationKey: String? = null

    // iPhone-style edit session state.
    @Volatile private var editGeneration = 0
    private var editSession = 0
    private var editOpen = false
    /** Video editor overlay (separate from the bitmap photo editor). */
    private var videoEditor: VideoEditor? = null
    private var editApplying = false
    private var editPosition = -1
    private var editSource: Bitmap? = null
    private var editPreviewBase: Bitmap? = null
    private var editPreviewBitmap: Bitmap? = null
    private var editFinalBitmap: Bitmap? = null
    private var editRenderedState: EditState? = null
    private var editOverlay: LinearLayout? = null
    private var editZoom: ZoomableImageView? = null
    private var editCropOverlay: CropOverlayView? = null
    private var editControlsHost: FrameLayout? = null
    private var editTopRevert: TextView? = null
    private var editState = EditState()
    private var editTool = EditTool.ADJUST
    private var editAdjustment = Adjustment.EXPOSURE
    private var editAspectChooserOpen = false
    private var editAdjustSnapping = false
    private var editAdjustSettle: Runnable? = null
    private var editPreviewPending: Runnable? = null
    private val editToolButtons = mutableMapOf<EditTool, LinearLayout>()
    private val editAdjustNames = mutableMapOf<Adjustment, TextView>()
    private var editAdjustScroll: HorizontalScrollView? = null
    private var editAdjustRow: LinearLayout? = null
    private var editAdjustSlider: EditSliderView? = null
    private val editFilterViews = mutableMapOf<PhotoFilter, LinearLayout>()
    private val editFilterThumbs = mutableMapOf<PhotoFilter, Bitmap>()
    private val editFilterThumbViews = mutableMapOf<PhotoFilter, ImageView>()
    private var editThumbSource: Bitmap? = null
    private var editFilterScroll: HorizontalScrollView? = null
    private var editFilterSlider: EditSliderView? = null
    private var editCropSlider: EditSliderView? = null
    private var editAspectButton: TextView? = null
    private var editAspectRow: LinearLayout? = null
    private val editAspectChips = mutableMapOf<CropAspect, TextView>()

    private class PageHolder(
        val root: FrameLayout,
        val zoom: ZoomableImageView,
        val progress: ProgressBar,
        val error: TextView,
    )

    private val pageHolders = mutableMapOf<Int, PageHolder>()
    private val pageBitmaps = mutableMapOf<Int, Bitmap>()
    private val pageInfos = mutableMapOf<Int, DecodedResult>()
    private val fullLoaded = mutableSetOf<Int>()
    private val loading = mutableSetOf<Int>()
    private val protectedBitmaps = mutableSetOf<Bitmap>()

    private val items = mutableListOf<PhotoItem>()
    private var chromeVisible = true

    @Volatile
    private var generation = 0

    private var slideshowOn = false
    private val slideshowRunnable = object : Runnable {
        override fun run() {
            if (!slideshowOn || items.size < 2) return
            pager.jumpTo((pager.currentItem + 1) % items.size)
            mainHandler.postDelayed(this, 3000L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        repository = PhotoRepository(applicationContext)
        thumbLoader = ThumbLoader(applicationContext, native)
        buildUi()
        val uris = intent?.getStringArrayListExtra(EXTRA_URIS)
        val stamp = intent?.getLongExtra(EXTRA_QUEUE_STAMP, 0L) ?: 0L
        val index = intent?.getIntExtra(EXTRA_INDEX, 0) ?: 0
        when {
            !uris.isNullOrEmpty() -> startWithUris(uris, index)
            stamp != 0L -> startWithQueue(stamp, index)
            else -> handleIntent(intent)
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        val uris = intent.getStringArrayListExtra(EXTRA_URIS)
        val stamp = intent.getLongExtra(EXTRA_QUEUE_STAMP, 0L)
        val index = intent.getIntExtra(EXTRA_INDEX, 0)
        when {
            !uris.isNullOrEmpty() -> startWithUris(uris, index)
            stamp != 0L -> startWithQueue(stamp, index)
            else -> handleIntent(intent)
        }
    }

    override fun onDestroy() {
        stopSlideshow()
        generation++
        editGeneration++
        editSession++
        editOpen = false
        videoEditor?.destroy()
        videoEditor = null
        editPreviewPending?.let { mainHandler.removeCallbacks(it) }
        editPreviewPending = null
        editAdjustSettle?.let { mainHandler.removeCallbacks(it) }
        editAdjustSettle = null
        editAdjustSnapping = false
        editZoom = null
        editOverlay = null
        editCropOverlay = null
        editControlsHost?.removeAllViews()
        editControlsHost = null
        editTopRevert = null
        // Filter thumbnails first: the cache can alias the preview base/source.
        for (bmp in editFilterThumbs.values.toSet()) {
            if (bmp !== editSource && bmp !== editPreviewBase && bmp !== editPreviewBitmap && bmp !== editFinalBitmap) {
                bmp.recycle()
            }
        }
        editFilterThumbs.clear()
        editThumbSource = null
        editPreviewBitmap?.let { if (it !== editSource && it !== editPreviewBase) it.recycle() }
        editPreviewBitmap = null
        editFinalBitmap?.let { if (it !== editSource && it !== editPreviewBase) it.recycle() }
        editFinalBitmap = null
        editPreviewBase?.let { if (it !== editSource) it.recycle() }
        editPreviewBase = null
        editSource?.let { protectedBitmaps.remove(it) }
        editSource = null
        for ((_, bmp) in pageBitmaps) if (bmp !in protectedBitmaps) bmp.recycle()
        pageBitmaps.clear()
        for (holder in pageHolders.values) {
            holder.root.findViewWithTag<RustVideoView>("rustVideo")?.release()
        }
        pageHolders.clear()
        super.onDestroy()
    }

    override fun onPause() {
        // Rust video pages pause with the activity; onResume picks
        // back up only pages the lifecycle itself paused.
        for (holder in pageHolders.values) {
            holder.root.findViewWithTag<RustVideoView>("rustVideo")?.pauseForLifecycle()
        }
        videoEditor?.onPause()
        super.onPause()
    }

    // ------------------------------------------------------------------
    // UI

    private fun buildUi() {
        rootView = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }
        Ui.edgeToEdge(this)

        pager = PagerLayout(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            createPage = { pos -> createPageView(pos) }
            destroyPage = { pos, view -> destroyPageView(pos, view as FrameLayout) }
            isCurrentZoomed = {
                pageHolders[pager.currentItem]?.zoom?.zoomMultiple()?.let { it > 1.01f } ?: false
            }
            onPageSelected = { pos -> onPageChanged(pos) }
            onDismissGesture = { finish() }
        }
        rootView.addView(pager)

        statusView = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 16f
            gravity = Gravity.CENTER
            setPadding(dp(24), dp(24), dp(24), dp(24))
            visibility = View.GONE
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER,
            )
        }
        rootView.addView(statusView)

        // iOS 26 top bar: a round glass back button on the left, the date
        // (location above it when known) inside a centered glass capsule, and
        // a round glass ellipsis button on the right.
        topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val topWrapper = FrameLayout(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP,
            )
            setPadding(dp(14), dp(6), dp(14), 0)
            addView(topBar, FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ))
        }
        Ui.padForBars(topWrapper, padTop = true)
        topBar.addView(circleButton(Glyphs.CHEVRON_LEFT, getString(R.string.back)) { finish() })
        val titles = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(dp(11), 0, dp(11), 0)
        }
        locationView = TextView(this).apply {
            setTextColor(0xE6FFFFFF.toInt()); textSize = 10.5f
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
            visibility = View.GONE
        }
        dateView = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 12.5f
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
        }
        titles.addView(locationView)
        titles.addView(dateView)
        val titleWrap = FrameLayout(this).apply {
            // Same 44dp height as the two round buttons so all three
            // top-bar controls share one uniform control size.
            layoutParams = LinearLayout.LayoutParams(0, dp(44), 1f)
            addView(
                glassCapsule(titles),
                FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.CENTER,
                ),
            )
        }
        topBar.addView(titleWrap)
        topBar.addView(circleButton(Glyphs.MORE, getString(R.string.more)) { showMoreMenu() })
        rootView.addView(topWrapper)

        infoPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Ui.glassDark(this@ViewerActivity, 20f)
            setPadding(dp(18), dp(12), dp(18), dp(12))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER,
            ).apply {
                leftMargin = dp(14)
                rightMargin = dp(14)
            }
            isClickable = true
            visibility = View.GONE
        }
        infoText = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 14f
            contentDescription = getString(R.string.info_description)
        }
        val infoClose = TextView(this).apply {
            text = getString(R.string.close)
            contentDescription = getString(R.string.close)
            setTextColor(Ui.accent)
            textSize = 15f
            gravity = Gravity.CENTER
            includeFontPadding = false
            minHeight = dp(48)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            isClickable = true
            Ui.pressFeedback(this)
            setOnClickListener { infoPanel.visibility = View.GONE }
        }
        infoPanel.addView(infoText)
        infoPanel.addView(infoClose)
        rootView.addView(infoPanel)

        // iPhone Photos bottom chrome, top to bottom: the video playback
        // scrubber (only on a video page), the thumbnail filmstrip, then
        // the floating action capsules.
        videoControls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = Ui.glassDark(this@ViewerActivity, 20f)
            setPadding(dp(6), dp(4), dp(14), dp(4))
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                leftMargin = dp(14)
                rightMargin = dp(14)
                bottomMargin = dp(8)
            }
        }
        videoPlayGlyph = GlyphView(this, Glyphs.PAUSE).apply {
            color = Color.WHITE
            layoutParams = FrameLayout.LayoutParams(dp(18), dp(18), Gravity.CENTER)
        }
        videoPlayPause = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(dp(36), dp(36))
            contentDescription = getString(R.string.video_pause)
            addView(videoPlayGlyph)
            setOnClickListener { currentRustVideo()?.togglePlay() }
            Ui.pressFeedback(this)
        }
        videoControls.addView(videoPlayPause)
        videoSeekBar = IosScrubberView(this).apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(36), 1f).apply {
                marginStart = dp(4)
                marginEnd = dp(6)
            }
            onScrubStart = {
                videoScrubbing = true
                currentRustVideo()?.setSeeking(true)
            }
            onScrub = { ms ->
                videoTime.text = timeLabel(ms.toLong())
            }
            onScrubEnd = { ms ->
                videoScrubbing = false
                currentRustVideo()?.let {
                    it.setSeeking(false)
                    it.seekTo(ms * 1_000_000L)
                }
            }
        }
        videoControls.addView(videoSeekBar)
        videoTime = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 12f
            includeFontPadding = false
            gravity = Gravity.CENTER_VERTICAL or Gravity.END
            minWidth = dp(38)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            text = timeLabel(0L)
        }
        videoControls.addView(videoTime)

        stripRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            // Centered when the queue fits on screen; scrolls when it does not.
            gravity = Gravity.CENTER
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            setPadding(dp(10), dp(4), dp(10), dp(8))
        }
        strip = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            isFillViewport = true
            contentDescription = getString(R.string.thumbnail_strip)
            addView(stripRow)
        }

        // iOS 26 bottom bar: round glass share on the left, heart/info/edit
        // together in a center glass pill, round glass trash on the right.
        val bottomRow = FrameLayout(this).apply {
            // Keep the floating capsules clear of the screen edges.
            setPadding(dp(14), 0, dp(14), dp(4))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        val circleParams = { side: Int ->
            // Match the 44dp height of the centre capsule's buttons so the
            // standalone Share / Delete circles are the same size as the rest.
            FrameLayout.LayoutParams(
                dp(44), dp(44), Gravity.CENTER_VERTICAL or side,
            )
        }
        val middleRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        favoriteButton = toolbarButton(Glyphs.HEART, getString(R.string.favorite_add)) { toggleFavorite() }
        middleRow.addView(favoriteButton)
        middleRow.addView(toolbarButton(Glyphs.INFO, getString(R.string.info)) { toggleInfo() })
        editButton = toolbarButton(Glyphs.EDIT, getString(R.string.edit)) { editCurrent() }
        middleRow.addView(editButton)
        bottomRow.addView(
            circleButton(Glyphs.SHARE, getString(R.string.share)) { showShareDialog() },
            circleParams(Gravity.START),
        )
        bottomRow.addView(
            glassCapsule(middleRow),
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.CENTER_VERTICAL or Gravity.CENTER_HORIZONTAL,
            ),
        )
        bottomRow.addView(
            circleButton(Glyphs.TRASH, getString(R.string.delete)) { confirmDeleteCurrent() },
            circleParams(Gravity.END),
        )
        bottomBar = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(bottomRow)
        }
        bottomChrome = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(videoControls)
            addView(strip)
            addView(bottomBar)
        }
        val bottomWrapper = FrameLayout(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM,
            )
            setPadding(0, 0, 0, dp(8))
            addView(bottomChrome)
        }
        Ui.padForBars(bottomWrapper, padBottom = true)
        rootView.addView(bottomWrapper)

        pager.onDismissProgress = { frac ->
            val alpha = (1f - frac.coerceIn(0f, 1f) * 0.85f)
            rootView.setBackgroundColor(Color.argb((alpha * 255).toInt(), 0, 0, 0))
        }

        setContentView(rootView)
        // The insets controller only exists once the decor view is attached.
        Ui.systemBarIcons(this, true)
        Ui.setSystemBarsHidden(this, !chromeVisible, true)
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            // Dialogs, pickers and transient swipes can bring the system
            // bars back; keep the media page truly full screen.
            Ui.setSystemBarsHidden(this, !chromeVisible, true)
        }
    }

    override fun onResume() {
        super.onResume()
        pageHolders[pager.currentItem]
            ?.root
            ?.findViewWithTag<RustVideoView>("rustVideo")
            ?.resumeFromLifecycle()
        videoEditor?.onResume()
        Ui.setSystemBarsHidden(this, !chromeVisible, true)
    }

    /**
     * One floating glass capsule around an action group.  No inner padding:
     * the capsule hugs its 44dp controls so it is exactly as tall as the
     * standalone round buttons beside it.
     */
    private fun glassCapsule(content: View): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            background = Ui.glassDark(this@ViewerActivity, 22f)
            addView(content)
        }

    /** Round 44dp dark-glass button with a 24dp SF-style glyph. */
    private fun circleButton(glyph: Int, description: String, onClick: () -> Unit): FrameLayout =
        FrameLayout(this).apply {
            contentDescription = description
            background = Ui.glassDark(this@ViewerActivity, 22f)
            layoutParams = LinearLayout.LayoutParams(dp(44), dp(44))
            addView(GlyphView(this@ViewerActivity, glyph).apply {
                tag = "glyph"
                color = Color.WHITE
                layoutParams = FrameLayout.LayoutParams(dp(24), dp(24), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
            setOnClickListener { onClick() }
        }

    /** Glass-pill icon button (no own background: the capsule provides it). */
    private fun toolbarButton(glyph: Int, description: String, onClick: () -> Unit): FrameLayout =
        FrameLayout(this).apply {
            contentDescription = description
            minimumWidth = dp(44)
            minimumHeight = dp(44)
            layoutParams = LinearLayout.LayoutParams(dp(44), dp(44))
            addView(GlyphView(this@ViewerActivity, glyph).apply {
                tag = "glyph"
                color = Color.WHITE
                layoutParams = FrameLayout.LayoutParams(dp(24), dp(24), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
            setOnClickListener { onClick() }
        }

    private fun dp(value: Int): Int = Ui.dp(this, value)

    override fun onBackPressed() {
        when {
            editOpen -> closeEdit(apply = false)
            videoEditor != null -> videoEditor?.onBackPressed()
            else -> super.onBackPressed()
        }
    }

    private fun toggleChrome() {
        chromeVisible = !chromeVisible
        if (chromeVisible) {
            topBar.visibility = View.VISIBLE
            bottomChrome.visibility = View.VISIBLE
        }
        val tv = if (chromeVisible) 0f else -dp(36).toFloat()
        val bv = if (chromeVisible) 0f else dp(36).toFloat()
        topBar.animate().alpha(if (chromeVisible) 1f else 0f)
            .translationY(tv).setDuration(220).setInterpolator(Ui.ease())
            .withEndAction { if (!chromeVisible) topBar.visibility = View.GONE }.start()
        bottomChrome.animate().alpha(if (chromeVisible) 1f else 0f)
            .translationY(bv).setDuration(220).setInterpolator(Ui.ease())
            .withEndAction { if (!chromeVisible) bottomChrome.visibility = View.GONE }.start()
        if (!chromeVisible) infoPanel.visibility = View.GONE
        // Tap once: hide the app chrome AND the system status/navigation
        // bars for an edge-to-edge full-screen media view. Tap again to
        // bring both back.
        Ui.setSystemBarsHidden(this, !chromeVisible, true)
    }

    /**
     * Rebuilds the iOS 26 thumbnail filmstrip: tiny rounded-square thumbs
     * with soft "more" dot indicators, the current one ringed in white.
     */
    private fun refreshStrip() {
        if (!::stripRow.isInitialized) return
        stripRow.removeAllViews()
        stripThumbs.clear()
        val size = dp(34)
        fun dotsGroup(): LinearLayout {
            val group = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply {
                    gravity = Gravity.CENTER_VERTICAL
                    marginStart = dp(4)
                    marginEnd = dp(4)
                }
            }
            for (i in 0..2) {
                group.addView(View(this).apply {
                    layoutParams = LinearLayout.LayoutParams(dp(4), dp(4)).apply {
                        marginStart = dp(4)
                        marginEnd = dp(4)
                    }
                    background = GradientDrawable().apply {
                        shape = GradientDrawable.OVAL
                        setColor(0x73FFFFFF)
                    }
                })
            }
            return group
        }
        // Ellipsis dots only stand in for media off that side of the
        // current page; a single item (or the first/last page) shows none
        // on the empty side.
        stripLeadingDots = dotsGroup()
        stripRow.addView(stripLeadingDots)
        for ((index, item) in items.withIndex()) {
            val holder = FrameLayout(this).apply {
                layoutParams = LinearLayout.LayoutParams(size, size).apply {
                    gravity = Gravity.CENTER_VERTICAL
                    marginStart = dp(3)
                    marginEnd = dp(3)
                }
                setPadding(dp(2), dp(2), dp(2), dp(2))
                contentDescription = getString(R.string.open_recent, item.name)
                setOnClickListener {
                    if (index != pager.currentItem) pager.jumpTo(index)
                }
            }
            val image = ImageView(this).apply {
                layoutParams = FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
                )
                scaleType = ImageView.ScaleType.CENTER_CROP
                setBackgroundColor(Ui.cellPlaceholder(this@ViewerActivity))
                roundClip(6f)
            }
            holder.addView(image)
            stripRow.addView(holder)
            stripThumbs.add(holder)
            thumbLoader.into(image, item, 80)
        }
        stripTrailingDots = dotsGroup()
        stripRow.addView(stripTrailingDots)
        syncStripSelection()
    }

    /** White ring + scroll the strip to follow the pager without rebuilding it. */
    private fun syncStripSelection() {
        if (!::stripRow.isInitialized) return
        val current = pager.currentItem.coerceIn(0, (items.size - 1).coerceAtLeast(0))
        stripLeadingDots?.visibility = if (current > 0) View.VISIBLE else View.GONE
        stripTrailingDots?.visibility =
            if (current < items.lastIndex) View.VISIBLE else View.GONE
        for ((index, child) in stripThumbs.withIndex()) {
            val active = index == pager.currentItem
            child.isSelected = active
            child.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(9).toFloat()
                setColor(Color.TRANSPARENT)
                setStroke(dp(2), if (active) Color.WHITE else Color.TRANSPARENT)
            }
        }
        strip.post {
            stripThumbs.getOrNull(pager.currentItem)?.let { child ->
                strip.smoothScrollTo((child.left - strip.width / 2 + child.width / 2).coerceAtLeast(0), 0)
            }
        }
    }

    // ------------------------------------------------------------------
    // Video scrubber (bottom chrome)

    private fun currentRustVideo(): RustVideoView? {
        val pos = pager.currentItem
        if (pos !in items.indices || items[pos].isVideo.not()) return null
        val holder = pageHolders[pos] ?: return null
        return holder.root.findViewWithTag<RustVideoView>("rustVideo")
    }

    /** Shows the scrubber only on a video page driven by the Rust player. */
    private fun updateVideoControls() {
        val rust = currentRustVideo()
        val visible = rust != null && rust.visibility == View.VISIBLE && rust.hasVideo()
        videoControls.visibility = if (visible) View.VISIBLE else View.GONE
        if (!visible) {
            videoControlPage = -1
            return
        }
        videoControlPage = pager.currentItem
        val durationMs = (rust.durationNs() / 1_000_000L).coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
        videoSeekBar.max = durationMs
        videoSeekBar.progress = 0
        videoTime.text = timeLabel(0L)
        updateVideoPlayGlyph(rust.isPlaying)
    }

    private fun updateVideoPlayGlyph(playing: Boolean) {
        videoPlayGlyph.which = if (playing) Glyphs.PAUSE else Glyphs.PLAY
        videoPlayPause.contentDescription =
            getString(if (playing) R.string.video_pause else R.string.video_play)
    }

    /** Wires the page's [RustVideoView] to the shared bottom scrubber. */
    private fun bindVideoControls(rust: RustVideoView) {
        rust.onProgress = { ptsNs ->
            if (videoControlPage == pager.currentItem && !videoScrubbing) {
                val ms = (ptsNs / 1_000_000L).coerceAtLeast(0L).coerceAtMost(videoSeekBar.max.toLong())
                videoSeekBar.progress = ms.toInt()
                videoTime.text = timeLabel(ms)
            }
        }
        rust.onPlayStateChanged = { playing ->
            if (videoControlPage == pager.currentItem) updateVideoPlayGlyph(playing)
        }
    }

    private fun timeLabel(ms: Long): String {
        val totalSeconds = max(0L, ms / 1000L)
        val minutes = totalSeconds / 60L
        val seconds = totalSeconds % 60L
        return "%d:%02d".format(minutes, seconds)
    }


    // ------------------------------------------------------------------
    // Queue setup

    private fun handleIntent(intent: Intent?) {
        if (intent == null) return
        val uris: List<Uri> = when (intent.action) {
            Intent.ACTION_VIEW -> listOfNotNull(intent.data)
            Intent.ACTION_SEND -> listOfNotNull(streamUri(intent))
            Intent.ACTION_SEND_MULTIPLE -> streamUris(intent)
            else -> emptyList()
        }
        if (uris.isNotEmpty()) startWithUris(uris.map { it.toString() }, 0)
        else showStatus(getString(R.string.unsupported_image))
    }

    private fun streamUri(intent: Intent): Uri? =
        if (Build.VERSION.SDK_INT >= 33) {
            intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra(Intent.EXTRA_STREAM) as? Uri
        }

    private fun streamUris(intent: Intent): List<Uri> {
        val list: ArrayList<*>? = if (Build.VERSION.SDK_INT >= 33) {
            intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableArrayListExtra<Uri>(Intent.EXTRA_STREAM)
        }
        return list?.filterIsInstance<Uri>() ?: emptyList()
    }

    /** Opens a [PhotoQueue] handoff from the gallery (or the tapped URI if the process restarted). */
    private fun startWithQueue(stamp: Long, index: Int) {
        val queue = PhotoQueue.take(stamp)
        if (queue != null) {
            showQueue(queue, index)
            for (item in queue) repository.addRecent(item.uri)
            return
        }
        val fallback = intent?.data?.toString()?.let { listOf(it) } ?: emptyList()
        if (fallback.isNotEmpty()) startWithUris(fallback, 0) else showStatus(getString(R.string.unsupported_image))
    }

    private fun startWithUris(uriStrings: List<String>, index: Int) {
        val uris = uriStrings.mapNotNull { runCatching { Uri.parse(it) }.getOrNull() }
        if (uris.isEmpty()) {
            showStatus(getString(R.string.unsupported_image))
            return
        }
        val gen = ++generation
        runOnExecutor {
            // Persistable grants from VIEW/SEND senders (review L12).
            for (uri in uris) repository.takePersistable(uri)
            val resolved = repository.resolveUris(uris)
            for (uri in uris) repository.addRecent(uri)
            runOnUiThread {
                if (gen != generation) return@runOnUiThread
                showQueue(resolved, index)
            }
        }
    }

    private fun showQueue(queue: List<PhotoItem>, index: Int) {
        val gen = ++generation
        videoEditor?.destroy()
        videoEditor = null
        pager.clearPages()
        for ((_, bmp) in pageBitmaps) if (bmp !in protectedBitmaps) bmp.recycle()
        pageBitmaps.clear(); pageInfos.clear(); fullLoaded.clear(); loading.clear()
        items.clear()
        pager.pageCount = 0
        if (queue.isEmpty()) {
            showStatus(getString(R.string.unsupported_image))
            return
        }
        statusView.visibility = View.GONE
        items.addAll(queue)
        refreshStrip()
        pager.pageCount = items.size
        pager.currentItem = index.coerceIn(0, items.lastIndex)
        pager.ensurePages()
        onPageChanged(pager.currentItem)
        // Guard against an immediate handoff being superseded.
        if (gen != generation) return
    }

    private fun runOnExecutor(block: () -> Unit) {
        try {
            executor.execute(block)
        } catch (_: RejectedExecutionException) {
            // Activity destroyed.
        }
    }

    private fun showStatus(text: String) {
        statusView.text = text
        statusView.visibility = View.VISIBLE
    }

    // ------------------------------------------------------------------
    // Pages

    private fun createPageView(position: Int): View {
        val item = items.getOrNull(position)
        val zoom = ZoomableImageView(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            contentDescription = getString(R.string.image_description)
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_YES
            onSingleTap = { toggleChrome() }
        }
        // Pure-Rust playback page (oc-player via JNI); the only video
        // path — no platform VideoView/MediaPlayer fallback.
        val rustVideo = RustVideoView(this).apply {
            tag = "rustVideo"
            visibility = View.GONE
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.CENTER,
            )
            onSingleTap = { toggleChrome() }
        }
        val progress = ProgressBar(this).apply {
            visibility = View.GONE
            contentDescription = getString(R.string.loading)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER,
            )
        }
        val error = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 15f
            gravity = Gravity.CENTER
            setPadding(dp(24), dp(24), dp(24), dp(24))
            visibility = View.GONE
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER,
            )
        }
        val root = FrameLayout(this).apply {
            setBackgroundColor(Color.TRANSPARENT)
            addView(zoom)
            addView(rustVideo)
            addView(progress)
            addView(error)
        }
        pageHolders[position] = PageHolder(root, zoom, progress, error)
        if (item?.isVideo == true) {
            // Videos play in place, framed by the same chrome; no bitmap
            // decode or zoom applies to them.
            zoom.visibility = View.GONE
            loadVideoPage(position, item, rustVideo)
        } else {
            loadPage(position)
        }
        return root
    }

    /**
     * Opens [item] with the pure-Rust player on the executor and
     * hands the handle to the page's [RustVideoView] on the UI thread.
     * Any failure (library missing, unreadable bytes, unsupported
     * container/codec, out of memory) shows the page's error state;
     * there is no platform VideoView fallback.
     */
    private fun loadVideoPage(
        position: Int,
        item: PhotoItem,
        rustVideo: RustVideoView,
    ) {
        val holder = pageHolders[position] ?: return
        holder.progress.visibility = View.VISIBLE
        holder.error.visibility = View.GONE
        val gen = generation
        runOnExecutor {
            var handle = 0L
            var opened: PlaybackInfo? = null
            var errorText: String? = null
            try {
                if (!PlaybackNative.libraryLoaded) {
                    throw IllegalStateException(getString(R.string.native_missing))
                }
                val bytes = contentResolver.openInputStream(item.uri)?.use { it.readBytes() }
                    ?: throw IllegalArgumentException("PLAYBACK_INVALID: cannot read the video")
                val result = playbackNative.openWithInfo(bytes)
                handle = result.first
                opened = result.second
            } catch (e: OutOfMemoryError) {
                errorText = getString(R.string.out_of_memory)
            } catch (e: Exception) {
                errorText = e.message ?: getString(R.string.unsupported_image)
            }
            val playerHandle = handle
            val info = opened
            runOnUiThread {
                if (gen != generation || pageHolders[position] !== holder) {
                    if (playerHandle != 0L) {
                        try {
                            playbackNative.close(playerHandle)
                        } catch (e: Exception) {
                            // Already closed.
                        }
                    }
                    return@runOnUiThread
                }
                holder.progress.visibility = View.GONE
                if (info != null && playerHandle != 0L) {
                    rustVideo.visibility = View.VISIBLE
                    rustVideo.onError = { message ->
                        holder.error.text = message
                        holder.error.visibility = View.VISIBLE
                    }
                    bindVideoControls(rustVideo)
                    rustVideo.start(
                        playbackNative,
                        playerHandle,
                        info,
                        playNow = position == pager.currentItem,
                    )
                    if (position == pager.currentItem) updateVideoControls()
                } else {
                    if (playerHandle != 0L) {
                        try {
                            playbackNative.close(playerHandle)
                        } catch (e: Exception) {
                            // Already closed.
                        }
                    }
                    rustVideo.visibility = View.GONE
                    holder.error.text = errorText ?: getString(R.string.unsupported_image)
                    holder.error.visibility = View.VISIBLE
                }
            }
        }
    }

    private fun destroyPageView(position: Int, root: FrameLayout) {
        val holder = pageHolders.remove(position)
        holder?.zoom?.setPhoto(null)
        (root.findViewWithTag<RustVideoView>("rustVideo"))?.release()
        val bmp = pageBitmaps.remove(position)
        pageInfos.remove(position)
        fullLoaded.remove(position)
        if (bmp != null && bmp !in protectedBitmaps) bmp.recycle()
    }

    private fun loadPage(position: Int) {
        val holder = pageHolders[position] ?: return
        val item = items.getOrNull(position) ?: return
        if (item.isVideo) return
        val wantFull = position == pager.currentItem
        if (pageBitmaps[position] != null && (!wantFull || position in fullLoaded)) return
        if (position in loading) return
        loading.add(position)
        holder.progress.visibility = View.VISIBLE
        holder.error.visibility = View.GONE
        val gen = generation
        runOnExecutor {
            var result: DecodedResult? = null
            var errorText: String? = null
            try {
                result = ImageDecoder.decodeFull(
                    applicationContext, item.uri, item.mime, native,
                    if (wantFull) HeicNative.DEFAULT_MAX_DIM else 512,
                )
            } catch (e: HeicDecodeException) {
                errorText = errorMessageFor(e)
            } catch (e: UnsatisfiedLinkError) {
                errorText = getString(R.string.native_missing)
            } catch (e: OutOfMemoryError) {
                errorText = getString(R.string.out_of_memory)
            } catch (e: Exception) {
                errorText = getString(R.string.unsupported_image) + "\n" + (e.message ?: e.javaClass.simpleName)
            }
            val res = result
            val err = errorText
            runOnUiThread {
                loading.remove(position)
                if (gen != generation) {
                    res?.bitmap?.recycle()
                    return@runOnUiThread
                }
                val currentHolder = pageHolders[position] ?: run {
                    res?.bitmap?.recycle()
                    return@runOnUiThread
                }
                currentHolder.progress.visibility = View.GONE
                if (res != null) {
                    val old = pageBitmaps[position]
                    pageBitmaps[position] = res.bitmap
                    pageInfos[position] = res
                    if (wantFull) fullLoaded.add(position)
                    currentHolder.zoom.setPhoto(res.bitmap)
                    // iOS-style soft appear: the decoded photo fades and
                    // settles in instead of popping.
                    currentHolder.zoom.alpha = 0f
                    currentHolder.zoom.scaleX = 0.985f
                    currentHolder.zoom.scaleY = 0.985f
                    currentHolder.zoom.animate().alpha(1f).scaleX(1f).scaleY(1f)
                        .setDuration(240).setInterpolator(Ui.ease()).start()
                    currentHolder.zoom.contentDescription = getString(
                        R.string.image_description_dims, res.bitmap.width, res.bitmap.height,
                    )
                    currentHolder.error.visibility = View.GONE
                    if (old != null && old !== res.bitmap && old !in protectedBitmaps) old.recycle()
                    if (position == pager.currentItem) {
                        updateChromeForCurrent()
                        if (infoPanel.visibility == View.VISIBLE) refreshInfo()
                    }
                } else {
                    currentHolder.error.text = err ?: getString(R.string.decode_failed)
                    currentHolder.error.visibility = View.VISIBLE
                }
            }
        }
    }

    private fun onPageChanged(position: Int) {
        if (position !in items.indices) return
        // Editing is per-photo: leave the toolbox when the page moves.
        if (editOpen) closeEdit(apply = false)
        videoEditor?.destroy()
        videoEditor = null
        // Only the visible video keeps playing; neighbours stay paused.
        for ((pos, holder) in pageHolders) {
            val rustVideo = holder.root.findViewWithTag<RustVideoView>("rustVideo")
            if (pos == position) {
                if (items.getOrNull(pos)?.isVideo == true) rustVideo?.resume()
            } else {
                rustVideo?.pause()
            }
        }
        syncStripSelection()
        updateVideoControls()
        updateChromeForCurrent()
        loadPage(position)
        if (infoPanel.visibility == View.VISIBLE) refreshInfo()
    }

    private fun currentItem(): PhotoItem? = items.getOrNull(pager.currentItem)
    private fun currentBitmap(): Bitmap? = pageBitmaps[pager.currentItem]

    private fun updateChromeForCurrent() {
        val item = currentItem() ?: return
        dateView.text = if (item.dateMs > 0) fullDateLabelOf(item.dateMs) else ""
        locationView.visibility = View.GONE
        locationView.text = ""
        val locKey = item.uri.toString()
        lastLocationKey = locKey
        runOnExecutor {
            val place = runCatching { ImageDecoder.readLocation(applicationContext, item.uri) }
                .getOrNull()
            if (place.isNullOrBlank()) return@runOnExecutor
            runOnUiThread {
                // The pager may have moved on while the EXIF read ran.
                if (lastLocationKey != locKey || isDestroyed) return@runOnUiThread
                locationView.text = place
                locationView.visibility = View.VISIBLE
            }
        }
        val fav = repository.isFavorite(item.uri)
        favoriteButton.findViewWithTag<GlyphView>("glyph")?.let { heart ->
            heart.color = if (fav) Ui.favorite else Color.WHITE
            heart.filled = fav
        }
        favoriteButton.contentDescription =
            getString(if (fav) R.string.favorite_remove else R.string.favorite_add)
        val hasPhoto = currentBitmap() != null || currentItem()?.isVideo == true
        favoriteButton.isEnabled = hasPhoto
        editButton.isEnabled = true
    }

    private fun errorMessageFor(e: HeicDecodeException): String {
        val heading = when (e.kind) {
            "brotli" -> getString(R.string.unsupported_brotli)
            "uncC-block" -> getString(R.string.unsupported_uncC_block)
            "mini-hdr" -> getString(R.string.unsupported_mini_hdr)
            "msf1-sequence" -> getString(R.string.unsupported_msf1_sequence)
            "icc" -> getString(R.string.unsupported_icc)
            "unsupported-feature" -> getString(R.string.unsupported_feature)
            else -> getString(R.string.unsupported_image)
        }
        val detail = e.message?.takeIf { it.isNotBlank() }
        return if (detail != null) "$heading\n$detail" else heading
    }

    // ------------------------------------------------------------------
    // Actions

    private fun toggleFavorite() {
        val item = currentItem() ?: return
        val nowFav = !repository.isFavorite(item.uri)
        repository.setFavorite(item.uri, nowFav)
        updateChromeForCurrent()
    }

    private fun toggleInfo() {
        if (infoPanel.visibility == View.VISIBLE) {
            infoPanel.visibility = View.GONE
        } else {
            infoPanel.visibility = View.VISIBLE
            refreshInfo()
        }
    }

    private fun refreshInfo() {
        val item = currentItem() ?: return
        infoText.text = getString(R.string.loading)
        val gen = generation
        val pos = pager.currentItem
        // Snapshot on the UI thread: the maps are plain and written here (review L15).
        val info = pageInfos[pos]
        runOnExecutor {
            val exif = runCatching { ImageDecoder.readExifBasics(applicationContext, item.uri) }
                .getOrDefault(emptyMap())
            val lines = mutableListOf<String>()
            lines.add(getString(R.string.info_name, item.name))
            lines.add(fullDateLabelOf(item.dateMs))
            if (item.sizeBytes > 0) lines.add(getString(R.string.info_size, formatBytes(item.sizeBytes)))
            if (info != null) {
                lines.add(getString(R.string.info_shown, info.bitmap.width, info.bitmap.height))
                lines.add(getString(R.string.info_original, info.originalWidth, info.originalHeight))
                lines.add(getString(R.string.info_alpha, if (info.hasAlpha) getString(R.string.yes) else getString(R.string.no)))
                lines.add(getString(R.string.info_downscaled, if (info.downscaled) getString(R.string.yes) else getString(R.string.no)))
            } else if (item.width > 0 && item.height > 0) {
                lines.add(getString(R.string.info_original, item.width, item.height))
            }
            lines.add(getString(R.string.info_format, info?.formatLabel ?: item.formatLabel))
            lines.add(getString(R.string.info_orientation))
            if (exif.isNotEmpty()) {
                lines.add(getString(R.string.info_exif_heading))
                for ((k, v) in exif) lines.add("$k: $v")
            } else {
                lines.add(getString(R.string.info_no_exif))
            }
            if (HeicNative.libraryLoaded) {
                lines.add(getString(R.string.info_native, runCatching { native.version() }.getOrDefault("?")))
            }
            val text = lines.joinToString("\n")
            runOnUiThread {
                if (gen == generation && pager.currentItem == pos) infoText.text = text
            }
        }
    }

    /**
     * Edit: opens the iPhone-Photos-style full-screen editor over the
     * current photo: Cancel / Revert / Done on top, a round-tool strip
     * (Adjust, Filters, Crop) at the bottom, live preview above it.
     * Done renders the result at full resolution (or reuses an
     * up-to-date preview) and installs it as the viewer's page bitmap;
     * Save copy publishes it.  Videos have no bitmap to edit.
     */
    private fun editCurrent() {
        val item = currentItem() ?: return
        if (item.isVideo) {
            openVideoEditor(item)
            return
        }
        val bitmap = currentBitmap() ?: return
        if (editOpen) return

        editSession++
        editGeneration++
        editOpen = true
        editApplying = false
        editPosition = pager.currentItem
        editSource = bitmap
        // Keep the source alive while the editor is open (a page reload
        // must not recycle the bitmap the preview renders from).
        protectedBitmaps.add(bitmap)
        editState = EditState()
        editTool = EditTool.ADJUST
        editAdjustment = Adjustment.EXPOSURE
        editAspectChooserOpen = false
        editAdjustSnapping = false
        editAdjustSettle?.let { mainHandler.removeCallbacks(it) }
        editAdjustSettle = null
        editRenderedState = null
        editPreviewBitmap = null
        editFinalBitmap = null
        editThumbSource = null
        editFilterThumbs.clear()
        editFilterViews.clear()
        editFilterThumbViews.clear()
        editToolButtons.clear()
        editAdjustNames.clear()
        editAspectChips.clear()
        infoPanel.visibility = View.GONE
        topBar.visibility = View.GONE
        bottomChrome.visibility = View.GONE

        // Preview base: a downscaled copy for large sources so slider drags
        // stay interactive; Done re-renders the untouched source at full res.
        val maxDim = max(bitmap.width, bitmap.height)
        val base = runCatching {
            if (maxDim > PREVIEW_MAX_PX) {
                val scale = PREVIEW_MAX_PX.toFloat() / maxDim
                val bw = max(1, (bitmap.width * scale).roundToInt())
                val bh = max(1, (bitmap.height * scale).roundToInt())
                Bitmap.createScaledBitmap(bitmap, bw, bh, true)
            } else {
                bitmap
            }
        }.getOrDefault(bitmap)
        editPreviewBase = base
        editThumbSource = base

        buildEditOverlay()
        editZoom?.setPhoto(base)
        editCropOverlay?.setImageSize(base.width, base.height)
        syncEditTopBar()
        // The opaque editor covers the viewer chrome; keep the pager from
        // drawing or receiving touches while editing.
        pager.visibility = View.INVISIBLE
    }

    /**
     * Video edit: opens the iOS-style video editor overlay (trim, audio mix,
     * adjust, filters, crop, pure-Rust export) over the viewer.  The page's
     * own video is paused while the editor drives its own Rust session; a
     * successful export becomes the current page's item.
     */
    private fun openVideoEditor(item: PhotoItem) {
        if (editOpen || videoEditor != null) return
        if (!PlaybackNative.libraryLoaded || !VideoExportNative.libraryLoaded) {
            Toast.makeText(this, getString(R.string.native_missing), Toast.LENGTH_LONG).show()
            return
        }
        currentRustVideo()?.pause()
        videoEditor = VideoEditor(this, rootView, item) { savedUri ->
            videoEditor = null
            if (isDestroyed) return@VideoEditor
            if (savedUri == null) {
                currentRustVideo()?.resume()
                updateVideoControls()
                updateChromeForCurrent()
                return@VideoEditor
            }
            val position = pager.currentItem
            runOnExecutor {
                val resolved = runCatching { repository.resolveUris(listOf(savedUri)) }.getOrDefault(emptyList())
                runOnUiThread {
                    if (isDestroyed || resolved.isEmpty()) return@runOnUiThread
                    val updated = ArrayList(items)
                    if (position in updated.indices) updated[position] = resolved[0] else updated.add(resolved[0])
                    showQueue(updated, position.coerceAtMost(updated.lastIndex))
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // iPhone-style editor chrome

    private fun buildEditOverlay() {
        val overlay = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.BLACK)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            isClickable = true
        }

        // Top bar: Cancel (blue, left) / Revert (centre, only when edited) / Done (bold blue, right).
        val topRow = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(44))
        }
        val cancel = editTopAction(getString(R.string.cancel), editBlue(), false) {
            closeEdit(apply = false)
        }
        topRow.addView(
            cancel,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.MATCH_PARENT,
                Gravity.START or Gravity.CENTER_VERTICAL,
            ).apply { leftMargin = dp(6) },
        )
        val revert = editTopAction(getString(R.string.revert), Color.WHITE, false) {
            if (editApplying) return@editTopAction
            revertEdit()
        }.apply { visibility = View.INVISIBLE }
        editTopRevert = revert
        topRow.addView(
            revert,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.MATCH_PARENT,
                Gravity.CENTER_HORIZONTAL or Gravity.CENTER_VERTICAL,
            ),
        )
        val done = editTopAction(getString(R.string.done), editBlue(), true) { finishEdit() }
        topRow.addView(
            done,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.MATCH_PARENT,
                Gravity.END or Gravity.CENTER_VERTICAL,
            ).apply { rightMargin = dp(6) },
        )
        val topWrapper = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            addView(topRow)
        }

        // Stage: live preview with the crop grid overlay on top in Crop.
        val stage = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            setBackgroundColor(Color.BLACK)
        }
        val zoom = ZoomableImageView(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            setBackgroundColor(Color.BLACK)
            contentDescription = getString(R.string.image_description)
            onSingleTap = null
        }
        val crop = CropOverlayView(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            visibility = View.GONE
        }
        stage.addView(zoom)
        stage.addView(crop)

        // Bottom black panel: per-tool controls + the three round tool buttons.
        val bottomWrapper = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        val bottomPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.BLACK)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        val host = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            // Tall enough for every tool tray (including crop ratio chips)
            // so switching tools never resizes the preview.
            minimumHeight = dp(168)
        }
        editControlsHost = host
        bottomPanel.addView(host)

        val strip = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            setPadding(dp(16), dp(4), dp(16), dp(8))
        }
        editToolButtons.clear()
        for (tool in EditTool.values()) {
            val item = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                setPadding(dp(4), dp(4), dp(4), dp(4))
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                contentDescription = editToolLabel(tool)
                isClickable = true
                setOnClickListener {
                    if (editApplying || editTool == tool) return@setOnClickListener
                    editTool = tool
                    editAspectChooserOpen = false
                    syncToolStrip()
                    rebuildEditControls()
                }
                Ui.pressFeedback(this)
            }
            val circle = FrameLayout(this).apply {
                layoutParams = LinearLayout.LayoutParams(dp(52), dp(52))
                background = GradientDrawable().apply {
                    shape = GradientDrawable.OVAL
                    setColor(Color.TRANSPARENT)
                }
                addView(GlyphView(this@ViewerActivity, editToolGlyph(tool)).apply {
                    tag = "glyph"
                    layoutParams = FrameLayout.LayoutParams(dp(26), dp(26), Gravity.CENTER)
                })
            }
            val label = TextView(this).apply {
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = dp(4) }
                text = editToolLabel(tool)
                textSize = 11f
                gravity = Gravity.CENTER
                maxLines = 1
            }
            item.addView(circle)
            item.addView(label)
            strip.addView(item)
            editToolButtons[tool] = item
        }
        bottomPanel.addView(strip)
        bottomWrapper.addView(bottomPanel)

        overlay.addView(topWrapper)
        overlay.addView(stage)
        overlay.addView(bottomWrapper)
        rootView.addView(overlay)
        // Attach first: the insets listener only fires once the wrapper is
        // in the hierarchy (a detached requestApplyInsets is a no-op).
        Ui.padForBars(topWrapper, padTop = true)
        Ui.padForBars(bottomWrapper, padBottom = true)

        editOverlay = overlay
        editZoom = zoom
        editCropOverlay = crop
        syncToolStrip()
        rebuildEditControls()
    }

    private fun editBlue(): Int = 0xFF0A84FF.toInt()

    private fun editTopAction(label: String, color: Int, bold: Boolean, onClick: () -> Unit): TextView =
        TextView(this).apply {
            text = label
            textSize = 17f
            gravity = Gravity.CENTER
            setTextColor(color)
            typeface = if (bold) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            setPadding(dp(12), 0, dp(12), 0)
            minHeight = dp(44)
            minWidth = dp(44)
            isClickable = true
            setOnClickListener { onClick() }
            Ui.pressFeedback(this)
        }

    private fun editToolLabel(tool: EditTool): String = when (tool) {
        EditTool.ADJUST -> getString(R.string.edit_adjust)
        EditTool.FILTERS -> getString(R.string.edit_filters)
        EditTool.CROP -> getString(R.string.edit_crop)
    }

    private fun editToolGlyph(tool: EditTool): Int = when (tool) {
        EditTool.ADJUST -> Glyphs.ADJUST
        EditTool.FILTERS -> Glyphs.FILTERS
        EditTool.CROP -> Glyphs.CROP
    }

    private fun syncEditTopBar() {
        editTopRevert?.visibility = if (editState.isNeutral) View.INVISIBLE else View.VISIBLE
    }

    private fun syncToolStrip() {
        for ((tool, item) in editToolButtons) {
            val selected = tool == editTool
            val circle = item.getChildAt(0) as? FrameLayout ?: continue
            circle.background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(if (selected) Color.WHITE else Color.TRANSPARENT)
            }
            circle.findViewWithTag<GlyphView>("glyph")?.let { glyph ->
                glyph.color = if (selected) Color.BLACK else Color.WHITE
                glyph.filled = true
            }
            (item.getChildAt(1) as? TextView)?.let { label ->
                label.setTextColor(if (selected) Color.WHITE else 0xB3FFFFFF.toInt())
                label.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            }
            item.isSelected = selected
        }
    }

    private fun syncEditOverlayForTool() {
        editCropOverlay?.visibility = if (editTool == EditTool.CROP) View.VISIBLE else View.GONE
    }

    private fun revertEdit() {
        editState = EditState()
        editAspectChooserOpen = false
        editAdjustSnapping = false
        editAdjustSettle?.let { mainHandler.removeCallbacks(it) }
        editAdjustSettle = null
        syncEditTopBar()
        rebuildEditControls()
        scheduleEditPreview(immediate = true)
    }

    // ------------------------------------------------------------------
    // Per-tool controls

    private fun rebuildEditControls() {
        val host = editControlsHost ?: return
        host.removeAllViews()
        editAdjustNames.clear()
        editAdjustScroll = null
        editAdjustRow = null
        editAdjustSlider = null
        editFilterViews.clear()
        editFilterThumbViews.clear()
        editFilterScroll = null
        editFilterSlider = null
        editCropSlider = null
        editAspectButton = null
        editAspectRow = null
        editAspectChips.clear()

        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER_VERTICAL,
            )
            setPadding(0, dp(4), 0, dp(6))
        }
        when (editTool) {
            EditTool.ADJUST -> buildAdjustControls(content)
            EditTool.FILTERS -> buildFilterControls(content)
            EditTool.CROP -> buildCropControls(content)
        }
        host.addView(content)
        syncEditOverlayForTool()
    }

    // ---- Adjust: centered name carousel + ruler slider ----

    private fun adjustmentItemWidth(): Int = dp(104)

    private fun buildAdjustControls(parent: LinearLayout) {
        val adjustments = Adjustment.values()
        val itemW = adjustmentItemWidth()
        val screenW = resources.displayMetrics.widthPixels
        val sidePad = ((screenW - itemW) / 2).coerceAtLeast(0)
        val itemH = dp(42)
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(sidePad, 0, sidePad, 0)
        }
        for (adj in adjustments) {
            val name = TextView(this).apply {
                text = adj.label
                textSize = 13.5f
                gravity = Gravity.CENTER
                maxLines = 1
                ellipsize = android.text.TextUtils.TruncateAt.END
                layoutParams = LinearLayout.LayoutParams(itemW, itemH)
                isClickable = true
                contentDescription = adj.label
                setOnClickListener { if (!editApplying) onAdjustmentTapped(adj) }
            }
            editAdjustNames[adj] = name
            row.addView(name)
        }
        val scroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = View.OVER_SCROLL_NEVER
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, itemH)
            addView(row)
            setOnScrollChangeListener { _, scrollX, _, _, _ ->
                if (editAdjustSnapping) return@setOnScrollChangeListener
                val idx = ((scrollX + itemW / 2) / itemW).coerceIn(0, adjustments.lastIndex)
                val adj = adjustments[idx]
                if (adj != editAdjustment) {
                    editAdjustment = adj
                    syncAdjustSelection()
                    configureAdjustSlider()
                }
            }
            setOnTouchListener { _, event ->
                if (event.actionMasked == MotionEvent.ACTION_DOWN) {
                    editAdjustSnapping = false
                    editAdjustSettle?.let { mainHandler.removeCallbacks(it) }
                    editAdjustSettle = null
                }
                false
            }
        }
        editAdjustScroll = scroll
        editAdjustRow = row
        parent.addView(scroll)

        val slider = EditSliderView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(2) }
            setPadding(dp(16), 0, dp(16), 0)
            onValueChanged = { value ->
                editState = editState.withAdjustment(editAdjustment, value)
                syncEditTopBar()
                scheduleEditPreview()
            }
            onValueCommitted = { _ -> scheduleEditPreview(immediate = true) }
        }
        editAdjustSlider = slider
        parent.addView(slider)
        syncAdjustSelection()
        configureAdjustSlider()
        val startX = editAdjustment.ordinal * itemW
        scroll.post { scroll.scrollTo(startX, 0) }
    }

    private fun onAdjustmentTapped(adj: Adjustment) {
        if (adj == editAdjustment) return
        editAdjustment = adj
        syncAdjustSelection()
        configureAdjustSlider()
        val target = adj.ordinal * adjustmentItemWidth()
        editAdjustSnapping = true
        editAdjustSettle?.let { mainHandler.removeCallbacks(it) }
        val settle = Runnable {
            editAdjustSnapping = false
            editAdjustSettle = null
            editAdjustScroll?.scrollTo(target, 0)
        }
        editAdjustSettle = settle
        mainHandler.postDelayed(settle, 320)
        editAdjustScroll?.smoothScrollTo(target, 0)
    }

    private fun syncAdjustSelection() {
        for ((adj, name) in editAdjustNames) {
            val selected = adj == editAdjustment
            name.setTextColor(if (selected) Color.WHITE else 0x99FFFFFF.toInt())
            name.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            name.isSelected = selected
        }
    }

    private fun configureAdjustSlider() {
        val slider = editAdjustSlider ?: return
        val adj = editAdjustment
        slider.contentDescription = adj.label
        slider.configure(
            min = adj.min,
            max = adj.max,
            defaultValue = adj.defaultValue,
            value = editState.adjustment(adj),
            step = 0.01f,
            formatter = { v ->
                if (Adjustment.isNeutral(v)) "0.00" else String.format(Locale.US, "%+.2f", v)
            },
        )
    }

    // ---- Filters: thumbnail carousel + strength slider ----

    private fun buildFilterControls(parent: LinearLayout) {
        val base = editPreviewBase ?: editSource ?: return
        if (editThumbSource == null) {
            editThumbSource = runCatching { createThumbSource(base) }.getOrNull()
        }
        val thumbSource = editThumbSource ?: base
        val itemW = dp(76)
        val ringSize = dp(66)
        val thumbSize = dp(60)
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), 0, dp(8), 0)
        }
        for (filter in PhotoFilter.values()) {
            // 60dp thumbs are generated synchronously: a few milliseconds each.
            val thumb = editFilterThumbs.getOrPut(filter) {
                if (filter == PhotoFilter.ORIGINAL) {
                    thumbSource
                } else {
                    runCatching {
                        EditEngine.render(thumbSource, EditState(filter = filter, filterIntensity = 1f))
                    }.getOrNull() ?: thumbSource
                }
            }
            val ring = FrameLayout(this).apply {
                layoutParams = LinearLayout.LayoutParams(ringSize, ringSize)
                setPadding(dp(3), dp(3), dp(3), dp(3))
                background = GradientDrawable().apply {
                    shape = GradientDrawable.RECTANGLE
                    cornerRadius = dp(9).toFloat()
                    setColor(Color.TRANSPARENT)
                }
            }
            val thumbView = ImageView(this).apply {
                layoutParams = FrameLayout.LayoutParams(thumbSize, thumbSize, Gravity.CENTER)
                scaleType = ImageView.ScaleType.CENTER_CROP
                setImageBitmap(thumb)
                roundClip(7f)
            }
            ring.addView(thumbView)
            val label = TextView(this).apply {
                text = filter.label
                textSize = 11f
                gravity = Gravity.CENTER
                maxLines = 1
                ellipsize = android.text.TextUtils.TruncateAt.END
                layoutParams = LinearLayout.LayoutParams(itemW, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(4)
                }
            }
            val item = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(itemW, ViewGroup.LayoutParams.WRAP_CONTENT)
                setPadding(0, dp(2), 0, dp(2))
                contentDescription = filter.label
                isClickable = true
                setOnClickListener { if (!editApplying) onFilterSelected(filter) }
                addView(ring)
                addView(label)
            }
            Ui.pressFeedback(item)
            editFilterViews[filter] = item
            editFilterThumbViews[filter] = thumbView
            row.addView(item)
        }
        val scroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = View.OVER_SCROLL_NEVER
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            addView(row)
        }
        editFilterScroll = scroll
        parent.addView(scroll)

        val slider = EditSliderView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(2) }
            setPadding(dp(16), 0, dp(16), 0)
            contentDescription = getString(R.string.edit_filter_strength)
            configure(
                min = 0f,
                max = 1f,
                defaultValue = 1f,
                value = editState.filterIntensity,
                step = 0f,
                formatter = { v -> "${(v * 100f).roundToInt()}%" },
            )
            onValueChanged = { value ->
                editState = editState.copy(filterIntensity = value)
                syncEditTopBar()
                scheduleEditPreview()
            }
            onValueCommitted = { _ -> scheduleEditPreview(immediate = true) }
        }
        editFilterSlider = slider
        parent.addView(slider)
        syncFilterSelection()
    }

    /** Centre-cropped square thumbnail source (60dp) for the filter carousel. */
    private fun createThumbSource(base: Bitmap): Bitmap {
        val sizePx = dp(60)
        val side = min(base.width, base.height)
        val x = (base.width - side) / 2
        val y = (base.height - side) / 2
        val cropped = Bitmap.createBitmap(base, x, y, side, side)
        val small = Bitmap.createScaledBitmap(cropped, sizePx, sizePx, true)
        if (cropped !== small && cropped !== base) cropped.recycle()
        return small
    }

    private fun clearFilterThumbnails() {
        // Several entries can alias editThumbSource when a render fails.
        for (bmp in editFilterThumbs.values.toSet()) {
            if (bmp !== editSource && bmp !== editPreviewBase &&
                bmp !== editPreviewBitmap && bmp !== editFinalBitmap) {
                bmp.recycle()
            }
        }
        editFilterThumbs.clear()
        editFilterThumbViews.clear()
        editThumbSource = null
    }

    private fun onFilterSelected(filter: PhotoFilter) {
        if (editState.filter == filter) return
        editState = editState.copy(filter = filter)
        syncFilterSelection()
        syncEditTopBar()
        scheduleEditPreview(immediate = true)
    }

    private fun syncFilterSelection() {
        for ((filter, item) in editFilterViews) {
            val selected = filter == editState.filter
            (item.getChildAt(0) as? FrameLayout)?.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(9).toFloat()
                setColor(Color.TRANSPARENT)
                if (selected) setStroke(dp(2), Color.WHITE)
            }
            (item.getChildAt(1) as? TextView)?.let { label ->
                label.setTextColor(if (selected) Color.WHITE else 0xB3FFFFFF.toInt())
                label.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            }
            item.isSelected = selected
        }
        editFilterSlider?.let { slider ->
            // Keep the slider's space reserved for Original too, so picking a
            // filter does not jump the tray or the preview.
            slider.visibility = if (editState.filter == PhotoFilter.ORIGINAL) View.INVISIBLE else View.VISIBLE
            slider.setValue(editState.filterIntensity, notify = false)
        }
        val selectedView = editFilterViews[editState.filter]
        if (selectedView != null) {
            editFilterScroll?.post {
                val sv = editFilterScroll ?: return@post
                if (selectedView.left < sv.scrollX) {
                    sv.smoothScrollTo(selectedView.left, 0)
                } else if (selectedView.right > sv.scrollX + sv.width) {
                    sv.smoothScrollTo(selectedView.right - sv.width, 0)
                }
            }
        }
    }

    // ---- Crop: straighten ruler + Rotate / Flip / Aspect row + ratio chips ----

    private fun buildCropControls(parent: LinearLayout) {
        val caption = TextView(this).apply {
            text = getString(R.string.edit_straighten)
            textSize = 11f
            setTextColor(0xB3FFFFFF.toInt())
            gravity = Gravity.CENTER
        }
        parent.addView(caption)

        val slider = EditSliderView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            setPadding(dp(16), 0, dp(16), 0)
            contentDescription = getString(R.string.edit_straighten)
            configure(
                min = -45f,
                max = 45f,
                defaultValue = 0f,
                value = editState.straightenDeg,
                step = 0.1f,
                formatter = { v ->
                    if (abs(v) < 0.05f) "0 deg" else String.format(Locale.US, "%+.1f deg", v)
                },
            )
            onValueChanged = { value ->
                editState = editState.copy(straightenDeg = value)
                syncEditTopBar()
                scheduleEditPreview()
            }
            onValueCommitted = { _ -> scheduleEditPreview(immediate = true) }
        }
        editCropSlider = slider
        parent.addView(slider)

        val actions = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(2) }
            setPadding(dp(12), 0, dp(12), 0)
        }
        actions.addView(editCropPill(Glyphs.ROTATE_LEFT, getString(R.string.edit_rotate), getString(R.string.edit_rotate)) {
            if (editApplying) return@editCropPill
            editState = editState.copy(quarterTurns = ((editState.quarterTurns + 3) % 4 + 4) % 4)
            syncEditTopBar()
            scheduleEditPreview(immediate = true)
        })
        actions.addView(editCropPill(Glyphs.FLIP, getString(R.string.edit_flip), getString(R.string.edit_flip)) {
            if (editApplying) return@editCropPill
            editState = editState.copy(flipHorizontal = !editState.flipHorizontal)
            syncEditTopBar()
            scheduleEditPreview(immediate = true)
        })
        val aspectPill = editCropPill(-1, aspectPillLabel(), getString(R.string.edit_aspect)) {
            if (editApplying) return@editCropPill
            editAspectChooserOpen = !editAspectChooserOpen
            syncCropControls()
        }
        editAspectButton = aspectPill.findViewWithTag("label")
        actions.addView(aspectPill)
        parent.addView(actions)

        val chipsRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(6) }
            setPadding(dp(12), 0, dp(12), 0)
            visibility = if (editAspectChooserOpen) View.VISIBLE else View.GONE
        }
        editAspectChips.clear()
        for (aspect in CropAspect.values()) {
            val chip = TextView(this).apply {
                text = aspect.label
                textSize = 12f
                gravity = Gravity.CENTER
                maxLines = 1
                layoutParams = LinearLayout.LayoutParams(0, dp(34), 1f).apply {
                    leftMargin = dp(4)
                    rightMargin = dp(4)
                }
                isClickable = true
                contentDescription = aspect.label
                setOnClickListener {
                    if (editApplying) return@setOnClickListener
                    editState = editState.copy(aspect = aspect)
                    editAspectChooserOpen = false
                    syncCropControls()
                    syncEditTopBar()
                    scheduleEditPreview(immediate = true)
                }
            }
            editAspectChips[aspect] = chip
            chipsRow.addView(chip)
        }
        editAspectRow = chipsRow
        parent.addView(chipsRow)
        syncCropControls()
    }

    private fun editCropPill(glyph: Int, label: String, description: String, onClick: () -> Unit): LinearLayout {
        val pill = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(0, dp(40), 1f).apply {
                leftMargin = dp(4)
                rightMargin = dp(4)
            }
            contentDescription = description
            isClickable = true
            background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(20).toFloat()
                setColor(0x1FFFFFFF)
            }
            setPadding(dp(6), 0, dp(6), 0)
            Ui.pressFeedback(this)
            setOnClickListener { onClick() }
        }
        if (glyph >= 0) {
            pill.addView(GlyphView(this, glyph).apply {
                color = Color.WHITE
                layoutParams = LinearLayout.LayoutParams(dp(18), dp(18)).apply { rightMargin = dp(5) }
            })
        }
        pill.addView(TextView(this).apply {
            tag = "label"
            text = label
            textSize = 12.5f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
        })
        return pill
    }

    private fun aspectPillLabel(aspect: CropAspect = editState.aspect): String =
        if (aspect == CropAspect.ORIGINAL) getString(R.string.edit_aspect_short)
        else aspect.label

    private fun syncCropControls() {
        editCropSlider?.setValue(editState.straightenDeg, notify = false)
        val aspectBtn = editAspectButton
        if (aspectBtn != null) {
            aspectBtn.text = aspectPillLabel()
            val pill = aspectBtn.parent as? View
            val highlighted = editState.aspect != CropAspect.ORIGINAL || editAspectChooserOpen
            pill?.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(20).toFloat()
                setColor(if (highlighted) 0x33FFFFFF else 0x1FFFFFFF)
            }
            pill?.isSelected = highlighted
        }
        editAspectRow?.visibility = if (editAspectChooserOpen) View.VISIBLE else View.GONE
        for ((aspect, chip) in editAspectChips) {
            val selected = aspect == editState.aspect
            chip.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(17).toFloat()
                setColor(if (selected) Color.WHITE else 0x1FFFFFFF)
            }
            chip.setTextColor(if (selected) Color.BLACK else Color.WHITE)
            chip.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            chip.isSelected = selected
        }
    }

    // ------------------------------------------------------------------
    // Preview + commit

    /** Coalesces slider drags into one background render. */
    private fun scheduleEditPreview(immediate: Boolean = false) {
        // While Done's full-res render runs, don't launch previews that
        // would supersede (cancel) it via editGeneration.
        if (!editOpen || editApplying) return
        editPreviewPending?.let { mainHandler.removeCallbacks(it) }
        val run = Runnable { renderEditPreview() }
        editPreviewPending = run
        mainHandler.postDelayed(run, if (immediate) 0L else 90L)
    }

    private fun renderEditPreview() {
        if (!editOpen) return
        val base = editPreviewBase ?: return
        val state = editState
        val session = editSession
        val gen = ++editGeneration
        runOnExecutor {
            val rendered = if (state.isNeutral) {
                null
            } else {
                EditEngine.render(base, state) { gen != editGeneration || session != editSession }
            }
            runOnUiThread {
                // A newer slider position or a closed editor superseded this render.
                if (session != editSession || gen != editGeneration || !editOpen || isDestroyed) {
                    if (rendered != null && rendered !== base && rendered !== editSource) rendered.recycle()
                    return@runOnUiThread
                }
                val old = editPreviewBitmap
                editPreviewBitmap = rendered
                editRenderedState = if (rendered != null) state else null
                val shown = rendered ?: base
                editZoom?.setPhoto(shown)
                editCropOverlay?.setImageSize(shown.width, shown.height)
                if (old != null && old !== rendered && old !== base && old !== editSource) old.recycle()
            }
        }
    }

    /**
     * Done: renders the full-resolution result (unless an up-to-date preview
     * already is the full-resolution source) and closes applying it.
     */
    private fun finishEdit() {
        if (!editOpen || editApplying) return
        val source = editSource ?: return
        val state = editState
        if (state.isNeutral) {
            closeEdit(apply = false)
            return
        }
        val base = editPreviewBase ?: source
        val canReusePreview = base === source &&
            editPreviewBitmap != null &&
            editRenderedState == state
        if (canReusePreview) {
            closeEdit(apply = true)
            return
        }

        val session = editSession
        val gen = ++editGeneration
        editPreviewPending?.let { mainHandler.removeCallbacks(it) }
        editPreviewPending = null
        editApplying = true
        editControlsHost?.alpha = 0.5f
        runOnExecutor {
            val rendered = EditEngine.render(source, state) { gen != editGeneration || session != editSession }
            runOnUiThread {
                if (session != editSession || !editOpen || isDestroyed) {
                    if (rendered != null && rendered !== source) rendered.recycle()
                    return@runOnUiThread
                }
                editApplying = false
                editControlsHost?.alpha = 1f
                if (rendered == null) {
                    if (state.isNeutral) {
                        closeEdit(apply = false)
                    } else {
                        Toast.makeText(
                            this@ViewerActivity, getString(R.string.out_of_memory), Toast.LENGTH_LONG,
                        ).show()
                    }
                    return@runOnUiThread
                }
                editFinalBitmap = rendered
                closeEdit(apply = true)
            }
        }
    }

    private fun closeEdit(apply: Boolean) {
        if (!editOpen) return
        editOpen = false
        editApplying = false
        editSession++
        editGeneration++
        editPreviewPending?.let { mainHandler.removeCallbacks(it) }
        editPreviewPending = null
        editAdjustSettle?.let { mainHandler.removeCallbacks(it) }
        editAdjustSettle = null
        editAdjustSnapping = false

        val position = editPosition
        val holder = pageHolders[position]
        val source = editSource
        source?.let { protectedBitmaps.remove(it) }
        val base = editPreviewBase
        val preview = editPreviewBitmap
        val finalBmp = editFinalBitmap
        val chosen: Bitmap? = if (apply) (finalBmp ?: preview)?.takeIf { it !== source } else null

        // Drop the filter thumbnail cache before releasing base/source identities.
        clearFilterThumbnails()

        if (chosen != null) {
            val old = pageBitmaps[position]
            pageBitmaps[position] = chosen
            pageInfos.remove(position)
            holder?.zoom?.setPhoto(chosen)
            holder?.zoom?.contentDescription =
                getString(R.string.image_description_dims, chosen.width, chosen.height)
            // Release everything that is not the new page bitmap or still protected.
            val seen = HashSet<Bitmap>()
            for (bmp in listOfNotNull(old, source, base, preview, finalBmp)) {
                if (!seen.add(bmp)) continue
                if (bmp !== chosen && bmp !== pageBitmaps[position] && bmp !in protectedBitmaps) {
                    bmp.recycle()
                }
            }
            Toast.makeText(this, getString(R.string.edit_applied_hint), Toast.LENGTH_LONG).show()
        } else {
            holder?.zoom?.setPhoto(source ?: pageBitmaps[position])
            val seen = HashSet<Bitmap>()
            for (bmp in listOfNotNull(base, preview, finalBmp)) {
                if (!seen.add(bmp)) continue
                if (bmp !== source && bmp !== pageBitmaps[position] && bmp !in protectedBitmaps) {
                    bmp.recycle()
                }
            }
        }
        editSource = null
        editPreviewBase = null
        editPreviewBitmap = null
        editFinalBitmap = null
        editRenderedState = null
        editPosition = -1

        editOverlay?.let { (it.parent as? ViewGroup)?.removeView(it) }
        editOverlay = null
        editZoom = null
        editCropOverlay = null
        editControlsHost?.removeAllViews()
        editControlsHost = null
        editTopRevert = null
        editToolButtons.clear()
        editAdjustNames.clear()
        editAdjustScroll = null
        editAdjustRow = null
        editAdjustSlider = null
        editFilterViews.clear()
        editFilterThumbViews.clear()
        editFilterScroll = null
        editFilterSlider = null
        editCropSlider = null
        editAspectButton = null
        editAspectRow = null
        editAspectChips.clear()
        pager.visibility = View.VISIBLE
        topBar.visibility = if (chromeVisible) View.VISIBLE else View.GONE
        bottomChrome.visibility = if (chromeVisible) View.VISIBLE else View.GONE
    }

    private fun formatBytes(size: Long): String = when {
        size < 1024 -> getString(R.string.bytes_unit, size)
        size < 1024 * 1024 -> getString(R.string.kib_unit, size.toDouble() / 1024.0)
        else -> getString(R.string.mib_unit, size.toDouble() / (1024.0 * 1024.0))
    }

    private fun confirmDeleteCurrent() {
        val item = currentItem() ?: return
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.delete_confirm_title))
            .setMessage(item.name + "\n" + getString(R.string.delete_confirm_body))
            .setPositiveButton(getString(R.string.delete)) { _, _ -> deleteCurrent(item) }
            .setNegativeButton(getString(R.string.close), null)
            .show()
    }

    private fun deleteCurrent(item: PhotoItem) {
        if (Build.VERSION.SDK_INT >= 30 && repository.isMediaStoreUri(item.uri)) {
            try {
                val request = MediaStore.createDeleteRequest(contentResolver, listOf(item.uri))
                @Suppress("DEPRECATION")
                startIntentSenderForResult(request.intentSender, REQUEST_DELETE_MEDIA, null, 0, 0, 0, null)
                return
            } catch (_: Exception) {
                // Fall through to direct delete.
            }
        }
        runOnExecutor {
            val ok = repository.deleteDirect(item.uri)
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                if (ok) {
                    removeFromList(item.uri)
                } else {
                    Toast.makeText(this, getString(R.string.delete_failed), Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    /**
     * Removes [uri] from the queue and rebuilds every pager page from
     * scratch (all positions shift).  Previously the holders were cleared
     * while the old page views stayed attached, so `ensurePages` never
     * recreated them and the pager went blank (review H1).
     */
    private fun removeFromList(uri: Uri) {
        val index = items.indexOfFirst { it.uri == uri }
        if (index < 0) {
            Toast.makeText(this, getString(R.string.delete_done), Toast.LENGTH_SHORT).show()
            return
        }
        val wasCurrent = index == pager.currentItem
        items.removeAt(index)
        generation++
        pager.clearPages()
        for ((_, bmp) in pageBitmaps) if (bmp !in protectedBitmaps) bmp.recycle()
        pageBitmaps.clear(); pageInfos.clear(); fullLoaded.clear(); loading.clear()
        if (items.isEmpty()) {
            finish()
            return
        }
        refreshStrip()
        pager.pageCount = items.size
        pager.currentItem = if (wasCurrent) index.coerceAtMost(items.lastIndex) else pager.currentItem
        pager.ensurePages()
        onPageChanged(pager.currentItem)
        Toast.makeText(this, getString(R.string.delete_done), Toast.LENGTH_SHORT).show()
    }

    @Deprecated("System delete confirmation result")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQUEST_DELETE_MEDIA && resultCode == RESULT_OK) {
            currentItem()?.let { removeFromList(it.uri) }
        }
    }

    private fun showMoreMenu() {
        val options = arrayOf(
            getString(R.string.save_copy),
            getString(R.string.set_wallpaper),
            if (slideshowOn) getString(R.string.slideshow_stop) else getString(R.string.slideshow_start),
        )
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.more))
            .setItems(options) { _, which ->
                when (which) {
                    0 -> saveCopy()
                    1 -> setWallpaper()
                    2 -> if (slideshowOn) stopSlideshow() else startSlideshow()
                }
            }
            .setNegativeButton(getString(R.string.close), null)
            .show()
    }

    private fun startSlideshow() {
        if (items.size < 2) return
        slideshowOn = true
        mainHandler.removeCallbacks(slideshowRunnable)
        mainHandler.postDelayed(slideshowRunnable, 3000L)
        Toast.makeText(this, getString(R.string.slideshow_on, 3), Toast.LENGTH_SHORT).show()
    }

    private fun stopSlideshow() {
        slideshowOn = false
        mainHandler.removeCallbacks(slideshowRunnable)
    }

    // ------------------------------------------------------------------
    // Share / save / wallpaper (bitmap captured + protected in flight)

    /** Opens the iPhone-Photos-style share sheet for the current item. */
    private fun showShareDialog() {
        val item = currentItem() ?: return
        if (items.isEmpty()) return
        val bitmap = if (item.isVideo) null else currentBitmap()
        ShareSheet(
            this,
            items.toList(),
            setOf(item.uri.toString()),
            thumbLoader,
            bitmap,
            item,
        ).show()
    }

    /** Encodes [bitmap] with our own `oc-image` PNG/JPEG encoder (no platform codec). */
    private fun encodeBitmap(bitmap: Bitmap, isJpeg: Boolean, quality: Int): ByteArray {
        val image = ImageNative()
        return if (isJpeg) image.encodeJpeg(bitmap, quality) else image.encodePng(bitmap)
    }

    private fun saveCopy() {
        val bitmap = currentBitmap() ?: return
        if (Build.VERSION.SDK_INT < 29 &&
            checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(arrayOf(Manifest.permission.WRITE_EXTERNAL_STORAGE), REQUEST_WRITE_STORAGE)
            Toast.makeText(this, getString(R.string.save_permission_needed), Toast.LENGTH_LONG).show()
            return
        }
        protectedBitmaps.add(bitmap)
        val baseName = (currentItem()?.name ?: "photo")
            .substringBeforeLast('.').ifBlank { "photo" }
            .replace(Regex("[^A-Za-z0-9._-]"), "_")
        runOnExecutor {
            var savedName: String? = null
            try {
                savedName = if (Build.VERSION.SDK_INT >= 29) {
                    saveViaMediaStore(bitmap, "$baseName.png")
                } else {
                    saveLegacy(bitmap, "$baseName.png")
                }
            } catch (_: Exception) {
                savedName = null
            } catch (_: OutOfMemoryError) {
                savedName = null
            }
            val name = savedName
            runOnUiThread {
                releaseProtected(bitmap)
                Toast.makeText(
                    this,
                    if (name != null) getString(R.string.save_done, name) else getString(R.string.save_failed),
                    Toast.LENGTH_LONG,
                ).show()
            }
        }
    }

    /**
     * Writes a PNG into Pictures/OpenCodecs.  IS_PENDING is cleared only
     * after the write succeeds; on any failure the pending row is deleted
     * so a partial/empty image is never published (review H2/M2).
     */
    private fun saveViaMediaStore(bitmap: Bitmap, fileName: String): String {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/OpenCodecs")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IllegalStateException("MediaStore insert failed")
        var written = false
        try {
            contentResolver.openOutputStream(uri)?.use { out ->
                out.write(encodeBitmap(bitmap, isJpeg = false, quality = 100))
                written = true
            } ?: throw IllegalStateException("MediaStore output stream unavailable")
            if (!written) throw IllegalStateException("PNG encoding failed")
        } catch (e: Exception) {
            runCatching { contentResolver.delete(uri, null, null) }
            throw e
        }
        val done = ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }
        contentResolver.update(uri, done, null, null)
        return fileName
    }

    private fun saveLegacy(bitmap: Bitmap, fileName: String): String {
        @Suppress("DEPRECATION")
        val dir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), "OpenCodecs")
        dir.mkdirs()
        val file = File(dir, fileName)
        FileOutputStream(file).use { out -> out.write(encodeBitmap(bitmap, isJpeg = false, quality = 100)) }
        android.media.MediaScannerConnection.scanFile(this, arrayOf(file.absolutePath), arrayOf("image/png"), null)
        return fileName
    }

    private fun setWallpaper() {
        val bitmap = currentBitmap() ?: return
        protectedBitmaps.add(bitmap)
        runOnExecutor {
            var ok = true
            try {
                WallpaperManager.getInstance(this).setBitmap(bitmap)
            } catch (_: Exception) {
                ok = false
            } catch (_: OutOfMemoryError) {
                ok = false
            }
            runOnUiThread {
                releaseProtected(bitmap)
                Toast.makeText(
                    this,
                    getString(if (ok) R.string.wallpaper_done else R.string.wallpaper_failed),
                    Toast.LENGTH_LONG,
                ).show()
            }
        }
    }

    private fun releaseProtected(bitmap: Bitmap) {
        protectedBitmaps.remove(bitmap)
        if (bitmap !== currentBitmap()) bitmap.recycle()
    }

    companion object {
        const val EXTRA_URIS = "org.opencodecs.ocphotos.URIS"
        const val EXTRA_INDEX = "org.opencodecs.ocphotos.INDEX"
        const val EXTRA_QUEUE_STAMP = "org.opencodecs.ocphotos.QUEUE_STAMP"
        private const val REQUEST_WRITE_STORAGE = 1002
        private const val REQUEST_DELETE_MEDIA = 3001
        /** Longest edge of the edit preview base; Done re-renders the source beyond this. */
        private const val PREVIEW_MAX_PX = 1440
    }
}
