package org.opencodecs.ocphotos

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.app.WallpaperManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.ActivityInfo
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
import android.util.Log
import android.view.Gravity
import android.view.HapticFeedbackConstants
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
    /** Reads metadata, which should not make pictures wait. */
    private val infoExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "photo-info").apply { isDaemon = true }
    }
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
    private lateinit var strip: FilmstripView
    /** Marks a motion photo, and plays it when tapped. */
    private lateinit var motionBadge: LinearLayout
    private lateinit var soundNote: TextView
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
    @Volatile private var lastLocationKey: String? = null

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
        /** Null for a photo. */
        val video: RustVideoView?,
        val progress: ProgressBar,
        val error: TextView,
    ) {
        /** Set when the page is torn down, so that queued work for it is skipped. */
        @Volatile
        var gone = false

        /** The video of a motion photo, once that is known. */
        var clip: MotionClip? = null
        /** Plays [clip] under the photo, which fades out meanwhile. */
        var motion: RustVideoView? = null
        /** The file has sound that cannot be decoded. */
        var soundUnsupported = false
        var hdrVideo = false
    }

    private val pageHolders = mutableMapOf<Int, PageHolder>()
    private val pageBitmaps = mutableMapOf<Int, Bitmap>()
    private val pageInfos = mutableMapOf<Int, DecodedResult>()
    private val fullLoaded = mutableSetOf<Int>()
    private val loading = mutableSetOf<Int>()
    private val protectedBitmaps = mutableSetOf<Bitmap>()
    /** Pages whose edited picture is not in a file yet. */
    private val unsaved = mutableSetOf<Int>()

    /** What was done to the originals of those, if that was a single edit. */
    private val unsavedEdits = mutableMapOf<Int, PhotoEdit?>()

    private val items = mutableListOf<PhotoItem>()
    private var chromeVisible = true

    @Volatile
    private var generation = 0

    private var slideshowOn = false
    private var slideShownMs = 0L
    private val slideshowRunnable = object : Runnable {
        override fun run() {
            if (!slideshowOn || items.size < 2) return
            // A video is shown to its end, but no longer than half a minute.
            val playing = currentRustVideo()?.takeIf { it.isPlaying }
            slideShownMs += SLIDE_MS
            if (playing != null && slideShownMs < minOf(playing.durationNs() / 1_000_000L, 30_000L)) {
                mainHandler.postDelayed(this, SLIDE_MS)
                return
            }
            slideShownMs = 0L
            pager.jumpTo((pager.currentItem + 1) % items.size)
            mainHandler.postDelayed(this, SLIDE_MS)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        repository = PhotoRepository(applicationContext)
        thumbLoader = ThumbLoader.get(this)
        buildUi()
        val uris = intent?.getStringArrayListExtra(EXTRA_URIS)
        val stamp = intent?.getLongExtra(EXTRA_QUEUE_STAMP, 0L) ?: 0L
        var index = intent?.getIntExtra(EXTRA_INDEX, 0) ?: 0
        // Recreated: go on with the photo that was shown.
        savedInstanceState?.getString(STATE_URI)?.let { shown ->
            val queue = PhotoQueue.take(stamp)
            val at = queue?.indexOfFirst { it.uri.toString() == shown } ?: -1
            if (at >= 0) {
                index = at
            } else if (uris.isNullOrEmpty()) {
                startWithUris(listOf(shown), 0)
                return
            }
        }
        when {
            !uris.isNullOrEmpty() -> startWithUris(uris, index)
            stamp != 0L -> startWithQueue(stamp, index)
            else -> handleIntent(intent)
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        currentItem()?.let { outState.putString(STATE_URI, it.uri.toString()) }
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
        // As with the source, a preview may be rendered from it right now.
        editPreviewBase = null
        // The executor may still render from the source; it is left to the
        // garbage collector then.
        editSource = null
        for ((_, bmp) in pageBitmaps) if (bmp !in protectedBitmaps) bmp.recycle()
        pageBitmaps.clear()
        for (holder in pageHolders.values) {
            holder.gone = true
            holder.zoom.setPhoto(null)
            holder.video?.release()
            holder.motion?.release()
        }
        pageHolders.clear()
        mainHandler.removeCallbacksAndMessages(null)
        // What is being decoded or saved is finished, and nothing more begun.
        executor.shutdown()
        infoExecutor.shutdownNow()
        super.onDestroy()
    }

    override fun onPause() {
        stopSlideshow()
        // Rust video pages pause with the activity; onResume picks
        // back up only pages the lifecycle itself paused.
        for (holder in pageHolders.values) {
            holder.video?.pauseForLifecycle()
        }
        stopMotion(pager.currentItem)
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
            destroyPage = { pos, _ -> destroyPageView(pos) }
            isCurrentZoomed = {
                pageHolders[pager.currentItem]?.zoom?.zoomMultiple()?.let { it > 1.01f } ?: false
            }
            onPageSelected = { pos -> onPageChanged(pos) }
            onDismissStart = { letBackgroundThrough(true) }
            onDismissCancelled = {
                letBackgroundThrough(false)
                fadeForDismiss(0f)
            }
            onDismissGesture = {
                finish()
                @Suppress("DEPRECATION")
                overridePendingTransition(0, android.R.anim.fade_out)
            }
            onSwipeUp = { if (infoPanel.visibility != View.VISIBLE) toggleInfo() }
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

        // Top bar: a round glass back button on the left, the date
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
        motionBadge = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(10), 0, dp(12), 0)
            // It looks lower than it is to touch.
            minimumHeight = dp(48)
            background = android.graphics.drawable.InsetDrawable(Ui.glassDark(this@ViewerActivity, 16f), 0, dp(8), 0, dp(8))
            contentDescription = getString(R.string.motion_play)
            visibility = View.GONE
            addView(GlyphView(this@ViewerActivity, Glyphs.MOTION).apply {
                color = Color.WHITE
                layoutParams = LinearLayout.LayoutParams(dp(18), dp(18))
            })
            addView(TextView(this@ViewerActivity).apply {
                text = getString(R.string.motion_badge)
                setTextColor(Color.WHITE)
                Ui.barTextSize(this, 12.5f)
                includeFontPadding = false
                setPadding(dp(6), 0, 0, 0)
            })
            Ui.pressFeedback(this)
            setOnClickListener { playMotion(pager.currentItem, held = false) }
        }
        topWrapper.addView(motionBadge, FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.START,
        ).apply { topMargin = dp(50) })
        Ui.padForBars(topWrapper, padTop = true)
        topBar.addView(circleButton(Glyphs.CHEVRON_LEFT, getString(R.string.back)) { finish() })
        val titles = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(dp(11), 0, dp(11), 0)
        }
        locationView = TextView(this).apply {
            setTextColor(0xE6FFFFFF.toInt())
            Ui.barTextSize(this, 11f)
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
            visibility = View.GONE
        }
        dateView = TextView(this).apply {
            setTextColor(Color.WHITE)
            Ui.barTextSize(this, 13f)
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
        }
        titles.addView(locationView)
        titles.addView(dateView)
        val titleWrap = FrameLayout(this).apply {
            // Same 48dp height as the two round buttons so all three
            // top-bar controls share one uniform control size.
            layoutParams = LinearLayout.LayoutParams(0, dp(48), 1f)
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
            background = Ui.panelDark(this@ViewerActivity, 20f)
            setPadding(dp(18), dp(12), dp(18), dp(12))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER,
            ).apply {
                marginStart = dp(14)
                marginEnd = dp(14)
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
            // On a dark panel in both themes.
            setTextColor(0xFF5AB0FF.toInt())
            textSize = 15f
            gravity = Gravity.CENTER
            includeFontPadding = false
            minHeight = dp(48)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            isClickable = true
            Ui.pressFeedback(this)
            setOnClickListener { showInfo(false) }
        }
        // Large text can make this taller than the screen.
        infoPanel.addView(android.widget.ScrollView(this).apply { addView(infoText) }, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f,
        ).apply { height = ViewGroup.LayoutParams.WRAP_CONTENT })
        infoPanel.addView(infoClose)
        rootView.addView(infoPanel)

        // Bottom controls, top to bottom: the video playback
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
                marginStart = dp(14)
                marginEnd = dp(14)
                bottomMargin = dp(8)
            }
        }
        videoPlayGlyph = GlyphView(this, Glyphs.PAUSE).apply {
            color = Color.WHITE
            layoutParams = FrameLayout.LayoutParams(dp(18), dp(18), Gravity.CENTER)
        }
        videoPlayPause = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(dp(48), dp(48))
            contentDescription = getString(R.string.video_pause)
            addView(videoPlayGlyph)
            setOnClickListener { currentRustVideo()?.togglePlay() }
            Ui.pressFeedback(this)
        }
        videoControls.addView(videoPlayPause)
        videoSeekBar = IosScrubberView(this).apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(48), 1f).apply {
                marginStart = dp(4)
                marginEnd = dp(6)
            }
            onScrubStart = {
                videoScrubbing = true
                currentRustVideo()?.beginScrub()
            }
            onScrub = { ms ->
                videoTime.text = timeLabel(ms.toLong())
                currentRustVideo()?.seekTo(ms * 1_000_000L)
            }
            onScrubEnd = { ms ->
                videoScrubbing = false
                currentRustVideo()?.endScrub(ms * 1_000_000L)
            }
        }
        videoControls.addView(videoSeekBar)
        videoTime = TextView(this).apply {
            setTextColor(Color.WHITE)
            Ui.barTextSize(this, 12f)
            includeFontPadding = false
            gravity = Gravity.CENTER_VERTICAL or Gravity.END
            minWidth = dp(38)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            text = timeLabel(0L)
        }
        videoControls.addView(videoTime)
        soundNote = TextView(this).apply {
            text = getString(R.string.sound_unsupported)
            setTextColor(0xCCFFFFFF.toInt())
            Ui.barTextSize(this, 12f)
            gravity = Gravity.CENTER
            visibility = View.GONE
            setPadding(dp(14), 0, dp(14), dp(6))
        }

        strip = FilmstripView(this, thumbLoader).apply {
            onSelect = { pager.jumpTo(it) }
        }

        // Bottom bar: round glass share on the left, heart/info/edit
        // together in a center glass pill, round glass trash on the right.
        val bottomRow = FrameLayout(this).apply {
            // Keep the floating capsules clear of the screen edges.
            setPadding(dp(14), 0, dp(14), dp(4))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        val circleParams = { side: Int ->
            // Match the 48dp height of the centre capsule's buttons so the
            // standalone Share / Delete circles are the same size as the rest.
            FrameLayout.LayoutParams(
                dp(48), dp(48), Gravity.CENTER_VERTICAL or side,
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
            addView(soundNote)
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

        pager.onDismissProgress = { fadeForDismiss(it) }

        setContentView(rootView)
        // The insets controller only exists once the decor view is attached.
        Ui.systemBarIcons(this, true)
        Ui.setSystemBarsHidden(this, !chromeVisible, true)
    }

    /** The photo is let go: black gives way to the grid, and the controls fade. */
    private fun fadeForDismiss(progress: Float) {
        val fraction = progress.coerceIn(0f, 1f)
        val alpha = ((1f - fraction * 1.6f).coerceIn(0f, 1f) * 255).toInt()
        rootView.setBackgroundColor(Color.argb(alpha, 0, 0, 0))
        val chrome = (1f - fraction * 5f).coerceIn(0f, 1f)
        topBar.alpha = chrome
        motionBadge.alpha = chrome
        bottomChrome.alpha = chrome
    }

    /**
     * While the photo is dragged down, the grid shows behind it.  At other times
     * the window is opaque, so that the system need not draw what is under it.
     */
    private fun letBackgroundThrough(through: Boolean) {
        if (Build.VERSION.SDK_INT < 30) return
        setTranslucent(through)
        window.setBackgroundDrawable(
            android.graphics.drawable.ColorDrawable(if (through) Color.TRANSPARENT else Color.BLACK),
        )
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
        pageHolders[pager.currentItem]?.video?.resumeFromLifecycle()
        videoEditor?.onResume()
        Ui.setSystemBarsHidden(this, !chromeVisible, true)
    }

    /**
     * One floating glass capsule around an action group.  No inner padding:
     * the capsule hugs its 48dp controls so it is exactly as tall as the
     * standalone round buttons beside it.
     */
    private fun glassCapsule(content: View): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            background = Ui.glassDark(this@ViewerActivity, 24f)
            addView(content)
        }

    /** Round 48dp dark-glass button with a 24dp glyph. */
    private fun circleButton(glyph: Int, description: String, onClick: () -> Unit): FrameLayout =
        FrameLayout(this).apply {
            contentDescription = description
            background = Ui.glassDark(this@ViewerActivity, 24f)
            layoutParams = LinearLayout.LayoutParams(dp(48), dp(48))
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
            minimumWidth = dp(48)
            minimumHeight = dp(48)
            layoutParams = LinearLayout.LayoutParams(dp(48), dp(48))
            addView(GlyphView(this@ViewerActivity, glyph).apply {
                tag = "glyph"
                color = Color.WHITE
                layoutParams = FrameLayout.LayoutParams(dp(24), dp(24), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
            setOnClickListener { onClick() }
        }

    private fun dp(value: Int): Int = Ui.dp(this, value)

    private val backGate = BackGate(this) { goBack() }

    private fun canGoBack(): Boolean =
        editOpen || videoEditor != null || infoPanel.visibility == View.VISIBLE

    @Deprecated("Called before API 33 only; see backGate")
    override fun onBackPressed() {
        @Suppress("DEPRECATION")
        if (canGoBack()) goBack() else super.onBackPressed()
    }

    private fun goBack() {
        when {
            editOpen -> leaveEdit()
            videoEditor != null -> videoEditor?.onBackPressed()
            else -> showInfo(false)
        }
    }

    /** To be called when an editor or the info opens or closes. */
    private fun onModeChanged() {
        backGate.enabled = canGoBack()
        // The editors need the height of an upright phone; there is room on others.
        val upright = (editOpen || videoEditor != null) && resources.configuration.smallestScreenWidthDp < 600
        val wanted = if (upright) ActivityInfo.SCREEN_ORIENTATION_SENSOR_PORTRAIT
        else ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        if (requestedOrientation != wanted) requestedOrientation = wanted
        updateColorMode()
    }

    private fun showInfo(shown: Boolean) {
        infoPanel.visibility = if (shown) View.VISIBLE else View.GONE
        if (shown) refreshInfo()
        onModeChanged()
    }

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        updateStrip()
    }

    /** On its side, a phone has no room for the filmstrip next to the photo. */
    private fun updateStrip() {
        val fits = resources.configuration.screenHeightDp >= 420
        strip.visibility = if (items.size > 1 && fits) View.VISIBLE else View.GONE
    }

    private fun toggleChrome() {
        // A tap ends the slideshow, which starts by hiding the controls.
        if (!chromeVisible) stopSlideshow()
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
        motionBadge.animate().alpha(if (chromeVisible) 1f else 0f)
            .translationY(tv).setDuration(220).setInterpolator(Ui.ease()).start()
        motionBadge.isClickable = chromeVisible
        bottomChrome.animate().alpha(if (chromeVisible) 1f else 0f)
            .translationY(bv).setDuration(220).setInterpolator(Ui.ease())
            .withEndAction { if (!chromeVisible) bottomChrome.visibility = View.GONE }.start()
        if (!chromeVisible) showInfo(false)
        // Tap once: hide the app chrome AND the system status/navigation
        // bars for an edge-to-edge full-screen media view. Tap again to
        // bring both back.
        Ui.setSystemBarsHidden(this, !chromeVisible, true)
    }

    // ------------------------------------------------------------------
    // Video scrubber (bottom chrome)

    private fun currentRustVideo(): RustVideoView? {
        val pos = pager.currentItem
        if (pos !in items.indices || items[pos].isVideo.not()) return null
        return pageHolders[pos]?.video
    }

    /** Shows the scrubber only on a video page driven by the Rust player. */
    private fun updateVideoControls() {
        val rust = currentRustVideo()
        val visible = rust != null && rust.visibility == View.VISIBLE && rust.hasVideo()
        videoControls.visibility = if (visible) View.VISIBLE else View.GONE
        soundNote.visibility =
            if (visible && pageHolders[pager.currentItem]?.soundUnsupported == true) View.VISIBLE else View.GONE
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
    private fun bindVideoControls(rust: RustVideoView, holder: PageHolder) {
        rust.onProgress = { ptsNs ->
            // The first picture is there; the thumbnail before it can go.
            if (holder.zoom.visibility == View.VISIBLE) {
                holder.zoom.visibility = View.GONE
                holder.zoom.setPhoto(null)
            }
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
        return String.format(Locale.US, "%d:%02d", minutes, seconds)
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
        onModeChanged()
        pager.clearPages()
        for ((_, bmp) in pageBitmaps) if (bmp !in protectedBitmaps) bmp.recycle()
        pageBitmaps.clear(); pageInfos.clear(); fullLoaded.clear(); loading.clear(); unsaved.clear()
        items.clear()
        pager.pageCount = 0
        if (queue.isEmpty()) {
            showStatus(getString(R.string.unsupported_image))
            return
        }
        statusView.visibility = View.GONE
        items.addAll(queue)
        strip.setItems(items.toList(), index.coerceIn(0, items.lastIndex))
        updateStrip()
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
            onHold = { held -> if (held) playMotion(position, held = true) else stopMotion(position) }
        }
        // Pure-Rust playback page (oc-player via JNI); the only video
        // path — no platform VideoView/MediaPlayer fallback.
        val video = if (item?.isVideo != true) null else RustVideoView(this).apply {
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
            // The thumbnail covers a video until its first picture is there.
            video?.let { addView(it) }
            addView(zoom)
            addView(progress)
            addView(error)
        }
        pageHolders[position] = PageHolder(root, zoom, video, progress, error)
        // What the grid has already is shown at once, and stays the loader's.
        val thumb = item?.let { thumbLoader.cached(it) }
        if (thumb != null) zoom.setPhoto(thumb) else if (video != null) zoom.visibility = View.GONE
        scheduleLoads()
        return root
    }

    private val loadPages = Runnable {
        val current = pager.currentItem
        for (position in listOf(current, current + 1, current - 1)) {
            if (position in pageHolders) loadPage(position)
        }
    }

    private var lastPageChange = 0L

    /**
     * Loads the page on screen and then its neighbours.  When pages fly by, as
     * with the filmstrip, only the one where it stops is decoded.
     */
    private fun scheduleLoads() {
        val now = android.os.SystemClock.uptimeMillis()
        val hurry = now - lastPageChange < 200L
        mainHandler.removeCallbacks(loadPages)
        mainHandler.postDelayed(loadPages, if (hurry) 120L else 0L)
    }

    /**
     * Opens [item] with the pure-Rust player on the executor and
     * hands the handle to the page's [RustVideoView] on the UI thread.
     * Any failure (library missing, unreadable bytes, unsupported
     * container/codec, out of memory) shows the page's error state;
     * there is no platform VideoView fallback.
     */
    private fun loadVideoPage(position: Int, item: PhotoItem, holder: PageHolder, rustVideo: RustVideoView) {
        if (rustVideo.visibility == View.VISIBLE || !loading.add(position)) return
        if (holder.zoom.drawable == null) holder.progress.visibility = View.VISIBLE
        holder.error.visibility = View.GONE
        runOnExecutor {
            if (holder.gone) return@runOnExecutor
            var handle = 0L
            var info: PlaybackInfo? = null
            var errorText: String? = null
            try {
                if (!PlaybackNative.libraryLoaded) {
                    throw IllegalStateException(getString(R.string.native_missing))
                }
                handle = ImageDecoder.openVideo(applicationContext, item.uri, playbackNative)
                info = PlaybackNative.parseInfo(playbackNative.info(handle))
            } catch (_: OutOfMemoryError) {
                errorText = getString(R.string.out_of_memory)
            } catch (e: Exception) {
                Log.w(TAG, "cannot open ${item.name}", e)
                errorText = getString(if (e is java.io.IOException) R.string.file_gone else R.string.video_unsupported)
            }
            val opened = info
            runOnUiThread {
                if (holder.gone || opened == null) {
                    if (handle != 0L) runCatching { playbackNative.close(handle) }
                }
                if (holder.gone) return@runOnUiThread
                loading.remove(position)
                holder.progress.visibility = View.GONE
                if (opened == null) {
                    holder.error.text = errorText ?: getString(R.string.unsupported_image)
                    holder.error.visibility = View.VISIBLE
                    return@runOnUiThread
                }
                holder.soundUnsupported = opened.soundUnsupported
                holder.hdrVideo = opened.hdr
                rustVideo.visibility = View.VISIBLE
                rustVideo.onError = { message ->
                    Log.w(TAG, "playback of ${item.name} failed: $message")
                    holder.error.text = getString(R.string.video_broken)
                    holder.error.visibility = View.VISIBLE
                }
                bindVideoControls(rustVideo, holder)
                rustVideo.start(
                    playbackNative, handle, opened,
                    playNow = position == pager.currentItem && !editOpen && videoEditor == null,
                )
                if (position == pager.currentItem) updateVideoControls()
            }
        }
    }

    private fun destroyPageView(position: Int) {
        val holder = pageHolders.remove(position)
        holder?.gone = true
        holder?.zoom?.setPhoto(null)
        holder?.video?.release()
        holder?.motion?.release()
        val bmp = pageBitmaps.remove(position)
        pageInfos.remove(position)
        fullLoaded.remove(position)
        loading.remove(position)
        unsaved.remove(position)
        if (bmp != null && bmp !in protectedBitmaps) bmp.recycle()
    }

    /** Longest edge for a neighbour: as sharp as the screen shows it unzoomed. */
    private val screenEdge: Int by lazy {
        val metrics = resources.displayMetrics
        max(metrics.widthPixels, metrics.heightPixels).coerceIn(1024, HeicNative.DEFAULT_MAX_DIM)
    }

    private fun loadPage(position: Int) {
        val holder = pageHolders[position] ?: return
        val item = items.getOrNull(position) ?: return
        holder.video?.let {
            loadVideoPage(position, item, holder, it)
            return
        }
        val wantFull = position == pager.currentItem
        if (pageBitmaps[position] != null && (!wantFull || position in fullLoaded)) return
        if (!loading.add(position)) return
        if (holder.zoom.drawable == null) holder.progress.visibility = View.VISIBLE
        holder.error.visibility = View.GONE
        runOnExecutor {
            // The user may have moved on while other pictures were decoded.
            if (holder.gone) return@runOnExecutor
            var result: DecodedResult? = null
            var errorText: String? = null
            try {
                result = ImageDecoder.decodeFull(
                    applicationContext, item.uri, item.mime, native,
                    if (wantFull) HeicNative.DEFAULT_MAX_DIM else screenEdge,
                    hdr = screenShowsHdr(this),
                )
            } catch (e: HeicDecodeException) {
                errorText = errorMessageFor(e)
            } catch (_: UnsatisfiedLinkError) {
                errorText = getString(R.string.native_missing)
            } catch (_: OutOfMemoryError) {
                errorText = getString(R.string.out_of_memory)
            } catch (e: Exception) {
                Log.w(TAG, "cannot open ${item.name}", e)
                errorText = getString(if (e is java.io.IOException) R.string.file_gone else R.string.unsupported_image)
            }
            val res = result
            val err = errorText
            runOnUiThread {
                if (holder.gone) {
                    res?.bitmap?.recycle()
                    return@runOnUiThread
                }
                loading.remove(position)
                holder.progress.visibility = View.GONE
                if (res == null) {
                    // A smaller version of it is better than a message over it.
                    if (pageBitmaps[position] == null) {
                        holder.error.text = err ?: getString(R.string.decode_failed)
                        holder.error.visibility = View.VISIBLE
                    }
                    whenFull = null
                    return@runOnUiThread
                }
                val old = pageBitmaps[position]
                val first = holder.zoom.drawable == null
                pageBitmaps[position] = res.bitmap
                pageInfos[position] = res
                if (wantFull || !res.downscaled) fullLoaded.add(position)
                holder.zoom.replacePhoto(res.bitmap)
                if (first) {
                    // Without a thumbnail before it, the photo fades in.
                    holder.zoom.alpha = 0f
                    holder.zoom.animate().alpha(1f).setDuration(200).setInterpolator(Ui.ease()).start()
                }
                holder.zoom.contentDescription = getString(
                    R.string.image_description_dims, res.originalWidth, res.originalHeight,
                )
                holder.error.visibility = View.GONE
                if (old != null && old !== res.bitmap && old !in protectedBitmaps) old.recycle()
                if (position == pager.currentItem) {
                    updateChromeForCurrent()
                    if (infoPanel.visibility == View.VISIBLE) refreshInfo()
                    if (position in fullLoaded) {
                        whenFull?.let { action ->
                            whenFull = null
                            action()
                        }
                    } else {
                        // It was a neighbour when this began.
                        loadPage(position)
                    }
                }
            }
        }
    }

    /** What waits for the photo in full size, such as opening the editor. */
    private var whenFull: (() -> Unit)? = null

    /**
     * Runs [action] when the current photo is there in full size, and not just
     * the smaller version that is shown right after a swipe.
     */
    private fun withFullPhoto(action: () -> Unit) {
        val position = pager.currentItem
        if (position in fullLoaded) {
            action()
            return
        }
        whenFull = action
        pageHolders[position]?.progress?.visibility = View.VISIBLE
        loadPage(position)
    }

    private fun onPageChanged(position: Int) {
        if (position !in items.indices) return
        PhotoQueue.lastShown = items[position].uri
        whenFull = null
        // Editing is per-photo: leave the toolbox when the page moves.
        if (editOpen) closeEdit(apply = false)
        videoEditor?.destroy()
        videoEditor = null
        onModeChanged()
        // Only the visible video keeps playing; neighbours stay paused.
        for ((pos, holder) in pageHolders) {
            if (pos == position) {
                holder.video?.resume()
            } else {
                holder.video?.pause()
                stopMotion(pos)
                if (holder.zoom.zoomMultiple() > 1.01f) holder.zoom.resetZoom()
            }
        }
        strip.setCurrent(position)
        updateVideoControls()
        updateChromeForCurrent()
        readLocation(items[position])
        findMotion(position)
        scheduleLoads()
        lastPageChange = android.os.SystemClock.uptimeMillis()
        if (infoPanel.visibility == View.VISIBLE) refreshInfo()
    }

    // ------------------------------------------------------------------
    // Motion photos

    /** Shows the badge if the photo has a video, and a moment of it once. */
    private fun findMotion(position: Int) {
        motionBadge.visibility = View.GONE
        val item = items.getOrNull(position) ?: return
        val holder = pageHolders[position] ?: return
        if (item.isVideo) return
        val current = { !holder.gone && position == pager.currentItem && items.getOrNull(position) === item }
        runOnInfoExecutor {
            if (!current()) return@runOnInfoExecutor
            if (item.liveVideo != null && MotionPhotos.match(applicationContext, item) == LiveMatch.DIFFERENT) {
                repository.keepApart(item)
                return@runOnInfoExecutor
            }
            val clip = MotionPhotos.find(applicationContext, item) ?: return@runOnInfoExecutor
            runOnUiThread {
                if (!current()) return@runOnUiThread
                holder.clip = clip
                motionBadge.visibility = View.VISIBLE
                motionBadge.isClickable = chromeVisible
                if (infoPanel.visibility == View.VISIBLE) refreshInfo()
                // Not for photos that only fly by.
                if (Ui.animationsOn(this)) mainHandler.postDelayed({
                    if (current() && !slideshowOn && holder.motion == null && holder.zoom.zoomMultiple() <= 1.01f) {
                        playMotion(position, held = false, moment = true)
                    }
                }, 400L)
            }
        }
    }

    /**
     * Plays the video of a motion photo in place of the photo: with sound when
     * the user asks for it, or silently the [moment] before the photo was taken.
     */
    private fun playMotion(position: Int, held: Boolean, moment: Boolean = false) {
        val holder = pageHolders[position] ?: return
        val clip = holder.clip ?: return
        if (position != pager.currentItem || editOpen || videoEditor != null) return
        holder.motion?.let { if (moment) return else dropMotion(holder, it) }
        if (held) holder.zoom.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        val view = RustVideoView(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.CENTER,
            )
        }
        holder.motion = view
        holder.root.addView(view, 0)
        runOnInfoExecutor {
            var info: PlaybackInfo? = null
            val handle = try {
                ImageDecoder.openVideo(applicationContext, clip.uri, playbackNative, clip.offset, clip.length)
                    .also { info = PlaybackNative.parseInfo(playbackNative.info(it)) }
            } catch (_: Exception) {
                0L
            } catch (_: OutOfMemoryError) {
                0L
            }
            runOnUiThread {
                val opened = info
                if (holder.gone || holder.motion !== view || opened == null || !opened.hasVideo) {
                    if (handle != 0L) runCatching { playbackNative.close(handle) }
                    if (holder.motion === view) dropMotion(holder, view)
                    return@runOnUiThread
                }
                val stillNs = if (clip.stillUs >= 0) clip.stillUs * 1000 else opened.durationNs / 2
                val endNs = stillNs.coerceIn(MOMENT_NS, max(MOMENT_NS, opened.durationNs))
                val startNs = if (moment) endNs - MOMENT_NS else 0L
                view.onProgress = { at ->
                    // The first picture is there.
                    if (at >= startNs) {
                        view.onProgress = null
                        holder.zoom.animate().alpha(0f).setDuration(120).setInterpolator(Ui.ease()).start()
                    }
                }
                view.onEnded = { endMotion(holder, view) }
                view.onError = { endMotion(holder, view) }
                view.start(playbackNative, handle, opened, playNow = !moment, loop = false)
                if (moment) {
                    view.setVolume(0f)
                    view.setTrim(startNs, endNs)
                    view.resume()
                }
            }
        }
    }

    private fun stopMotion(position: Int) {
        val holder = pageHolders[position] ?: return
        holder.motion?.let { endMotion(holder, it) }
    }

    /** Fades back to the photo and lets go of the video behind it. */
    private fun endMotion(holder: PageHolder, view: RustVideoView) {
        if (holder.motion !== view) return
        view.pause()
        view.onProgress = null
        holder.zoom.animate().cancel()
        holder.zoom.animate().alpha(1f).setDuration(180).setInterpolator(Ui.ease())
            .withEndAction { if (holder.motion === view) dropMotion(holder, view) }.start()
    }

    private fun dropMotion(holder: PageHolder, view: RustVideoView) {
        holder.motion = null
        holder.zoom.animate().cancel()
        holder.zoom.alpha = 1f
        view.release()
        holder.root.removeView(view)
    }

    /** Saves the video of the motion photo on screen, or the photo without it. */
    private fun saveMotionPart(video: Boolean) {
        val item = currentItem() ?: return
        val clip = pageHolders[pager.currentItem]?.clip ?: return
        saveNew({ saver -> if (video) saver.saveMotionVideo(item, clip) else saver.saveStill(item, clip) })
    }

    private fun currentItem(): PhotoItem? = items.getOrNull(pager.currentItem)
    private fun currentBitmap(): Bitmap? = pageBitmaps[pager.currentItem]

    /**
     * The window shows HDR only with a photo that has it, as everything else would
     * be dimmer next to it, and the battery would last less.
     */
    private fun updateColorMode() {
        if (Build.VERSION.SDK_INT < 34) return
        val hdr = !editOpen && videoEditor == null && pageInfos[pager.currentItem]?.hdr == true &&
            currentBitmap()?.hasGainmap() == true
        val mode = if (hdr) ActivityInfo.COLOR_MODE_HDR else ActivityInfo.COLOR_MODE_DEFAULT
        if (window.colorMode != mode) window.colorMode = mode
    }

    private fun updateChromeForCurrent() {
        updateColorMode()
        val item = currentItem() ?: return
        dateView.text = if (item.dateMs > 0) fullDateLabelOf(item.dateMs) else ""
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

    private fun readLocation(item: PhotoItem) {
        locationView.visibility = View.GONE
        locationView.text = ""
        if (item.isVideo) return
        val key = item.uri.toString()
        lastLocationKey = key
        runOnInfoExecutor {
            // Skipped when the user has moved on already.
            if (lastLocationKey != key) return@runOnInfoExecutor
            val place = ImageDecoder.readLocation(applicationContext, item.uri)
            if (place.isNullOrBlank()) return@runOnInfoExecutor
            runOnUiThread {
                if (lastLocationKey != key || isDestroyed) return@runOnUiThread
                locationView.text = place
                locationView.visibility = View.VISIBLE
            }
        }
    }

    private fun runOnInfoExecutor(block: () -> Unit) {
        try {
            infoExecutor.execute(block)
        } catch (_: RejectedExecutionException) {
            // Activity destroyed.
        }
    }

    private fun errorMessageFor(e: HeicDecodeException): String {
        // The user cannot do anything with the details.
        Log.w(TAG, "cannot decode (${e.kind}): ${e.message}")
        return getString(R.string.unsupported_image)
    }

    // ------------------------------------------------------------------
    // Actions

    private fun toggleFavorite() {
        val item = currentItem() ?: return
        val nowFav = !repository.isFavorite(item.uri)
        repository.setFavorite(item.uri, nowFav)
        updateChromeForCurrent()
        favoriteButton.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
    }

    private fun toggleInfo() {
        showInfo(infoPanel.visibility != View.VISIBLE)
    }

    private fun refreshInfo() {
        val item = currentItem() ?: return
        val pos = pager.currentItem
        // Snapshot on the UI thread: the maps are plain and written here (review L15).
        val info = pageInfos[pos]
        val silent = pageHolders[pos]?.soundUnsupported == true
        val hdr = info?.hdr == true || pageHolders[pos]?.hdrVideo == true
        infoText.text = describe(item, info, emptyMap(), silent, hdr)
        runOnInfoExecutor {
            val exif = if (item.isVideo) emptyMap() else ImageDecoder.readExifBasics(applicationContext, item.uri)
            runOnUiThread {
                if (!isDestroyed && currentItem() === item) infoText.text = describe(item, info, exif, silent, hdr)
            }
        }
    }

    private fun describe(
        item: PhotoItem, info: DecodedResult?, exif: Map<String, String>, soundUnsupported: Boolean,
        hdr: Boolean,
    ): String {
        val lines = mutableListOf(fullDateLabelOf(item.dateMs), item.name)
        if (item.bucket.isNotBlank()) lines.add(getString(R.string.info_folder, item.bucket))
        val width = info?.originalWidth ?: item.width
        val height = info?.originalHeight ?: item.height
        val facts = mutableListOf<String>()
        if (width > 0 && height > 0) {
            facts.add(getString(R.string.dimensions, width, height))
            if (!item.isVideo) facts.add(getString(R.string.info_megapixels, width.toDouble() * height / 1e6))
        }
        durationLabelOf(item.durationMs).takeIf { it.isNotEmpty() }?.let { facts.add(it) }
        if (item.sizeBytes > 0) facts.add(formatBytes(item.sizeBytes))
        facts.add(info?.formatLabel ?: item.formatLabel)
        if (hdr) facts.add(getString(R.string.info_hdr))
        if (MotionPhotos.isKnown(item) == true) facts.add(getString(R.string.motion_photo))
        if (soundUnsupported) facts.add(getString(R.string.sound_unsupported))
        lines.add("")
        lines.add(facts.joinToString("  ·  "))
        val camera = exif["Camera"]
        val exposure = exif["Exposure"]
        if (camera != null || exposure != null) lines.add("")
        camera?.let { lines.add(it) }
        exposure?.let { lines.add(it) }
        exif["GPS"]?.let { lines.add(it) }
        exif["Description"]?.let { lines.add(it) }
        return lines.joinToString("\n")
    }

    /**
     * Edit: opens the iPhone-Photos-style full-screen editor over the
     * current photo: Cancel / Revert / Done on top, a round-tool strip
     * (Adjust, Filters, Crop) at the bottom, live preview above it.
     * Done renders the result at full resolution (or reuses an
     * up-to-date preview), shows it and saves it as a new photo; the
     * original stays as it is.  Videos have an editor of their own.
     */
    private fun editCurrent() {
        val item = currentItem() ?: return
        if (item.isVideo) {
            openVideoEditor(item)
            return
        }
        if (editOpen) return
        withFullPhoto { openPhotoEditor() }
    }

    private fun openPhotoEditor() {
        val bitmap = currentBitmap() ?: return
        if (editOpen) return
        stopSlideshow()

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
        showInfo(false)
        topBar.visibility = View.GONE
        motionBadge.visibility = View.GONE
        stopMotion(pager.currentItem)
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
        updateColorMode()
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
        showInfo(false)
        videoEditor = VideoEditor(this, rootView, item) { savedUri ->
            videoEditor = null
            onModeChanged()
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
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(48))
        }
        val cancel = editTopAction(getString(R.string.cancel), editBlue(), false) {
            leaveEdit()
        }
        topRow.addView(
            cancel,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.MATCH_PARENT,
                Gravity.START or Gravity.CENTER_VERTICAL,
            ).apply { marginStart = dp(6) },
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
            ).apply { marginEnd = dp(6) },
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
                Ui.barTextSize(this, 11f)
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
            Ui.barTextSize(this, 17f)
            gravity = Gravity.CENTER
            setTextColor(color)
            typeface = if (bold) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            setPadding(dp(12), 0, dp(12), 0)
            minHeight = dp(48)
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
                Ui.barTextSize(this, 13.5f)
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
                Ui.barTextSize(this, 11f)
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
            Ui.barTextSize(this, 11f)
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
                Ui.barTextSize(this, 12f)
                gravity = Gravity.CENTER
                maxLines = 1
                layoutParams = LinearLayout.LayoutParams(0, dp(34), 1f).apply {
                    marginStart = dp(4)
                    marginEnd = dp(4)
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
                marginStart = dp(4)
                marginEnd = dp(4)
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
                layoutParams = LinearLayout.LayoutParams(dp(18), dp(18)).apply { marginEnd = dp(5) }
            })
        }
        pill.addView(TextView(this).apply {
            tag = "label"
            text = label
            Ui.barTextSize(this, 12.5f)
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

    /** Cancel and back: asks first when there is something to lose. */
    private fun leaveEdit() {
        if (editState == EditState()) {
            closeEdit(apply = false)
            return
        }
        AlertDialog.Builder(this)
            .setMessage(getString(R.string.discard_question))
            .setPositiveButton(getString(R.string.discard)) { _, _ -> closeEdit(apply = false) }
            .setNegativeButton(getString(R.string.keep_editing), null)
            .show()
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
            // A decode of the original that is still running must not replace it.
            fullLoaded.add(position)
            val first = unsaved.add(position)
            unsavedEdits[position] = source?.takeIf { first }?.let { PhotoEdit(editState, it.width, it.height) }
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
            saveEdited(position, chosen)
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
        onModeChanged()
        if (pageHolders[pager.currentItem]?.clip != null && chosen == null) motionBadge.visibility = View.VISIBLE
        topBar.visibility = if (chromeVisible) View.VISIBLE else View.GONE
        bottomChrome.visibility = if (chromeVisible) View.VISIBLE else View.GONE
    }

    /** Writes an edited photo to a new file, which then takes its page. */
    private fun saveEdited(position: Int, bitmap: Bitmap) {
        val original = items.getOrNull(position) ?: return
        val holder = pageHolders[position] ?: return
        save(original, bitmap, "_edited") { uri ->
            if (uri == null || holder.gone || items.getOrNull(position) !== original) return@save
            unsaved.remove(position)
            val edit = unsavedEdits.remove(position)
            runOnInfoExecutor {
                val saved = repository.resolveUri(uri) ?: return@runOnInfoExecutor
                runOnUiThread {
                    if (holder.gone || items.getOrNull(position) !== original) return@runOnUiThread
                    items[position] = saved
                    strip.setItems(items.toList(), pager.currentItem)
                    if (edit != null && screenShowsHdr(this)) {
                        // The new file can have a gain map.
                        fullLoaded.remove(position)
                        loadPage(position)
                    }
                    if (position == pager.currentItem) {
                        updateChromeForCurrent()
                        PhotoQueue.lastShown = saved.uri
                    }
                }
            }
        }
    }

    private fun formatBytes(size: Long): String = when {
        size < 1024 -> getString(R.string.bytes_unit, size)
        size < 1024 * 1024 -> getString(R.string.kib_unit, size.toDouble() / 1024.0)
        else -> getString(R.string.mib_unit, size.toDouble() / (1024.0 * 1024.0))
    }

    /**
     * On API 30+ the system asks, and keeps the photo in its trash for 30 days;
     * see "Recently Deleted" in the library.  Otherwise it is gone at once.
     */
    private fun confirmDeleteCurrent() {
        val item = currentItem() ?: return
        stopSlideshow()
        runOnInfoExecutor {
            val files = repository.filesOf(listOf(item), setOf(item.uri.toString()))
            runOnUiThread { if (!isDestroyed && currentItem() === item) confirmDelete(item, files) }
        }
    }

    private fun confirmDelete(item: PhotoItem, files: PhotoRepository.FileSet) {
        val trash = Build.VERSION.SDK_INT >= 30 && files.uris.all { repository.isMediaStoreUri(it) }
        if (trash && !files.hasMore) {
            moveToTrash(item, files.uris)
            return
        }
        val count = files.uris.size
        val message = when {
            !files.hasMore -> resources.getQuantityString(R.plurals.delete_forever_body, count, count)
            trash -> resources.getQuantityString(R.plurals.delete_with_videos, 1, 1, count)
            else -> resources.getQuantityString(R.plurals.delete_with_videos, 1, 1, count) + "\n" +
                resources.getQuantityString(R.plurals.delete_forever_body, count, count)
        }
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.delete_confirm_title))
            .setMessage(item.name + "\n" + message)
            .setPositiveButton(getString(R.string.delete)) { _, _ ->
                if (trash) moveToTrash(item, files.uris) else deleteForever(item, files.uris)
            }
            .setNegativeButton(getString(R.string.cancel), null)
            .show()
    }

    /** API 30+: the system asks, too. */
    private fun moveToTrash(item: PhotoItem, uris: List<Uri>) {
        if (Build.VERSION.SDK_INT < 30) return
        try {
            val request = MediaStore.createTrashRequest(contentResolver, uris, true)
            deleting = item.uri
            @Suppress("DEPRECATION")
            startIntentSenderForResult(request.intentSender, REQUEST_DELETE_MEDIA, null, 0, 0, 0, null)
        } catch (_: Exception) {
            Toast.makeText(this, getString(R.string.delete_failed), Toast.LENGTH_LONG).show()
        }
    }

    /** The item that the system asks about. */
    private var deleting: Uri? = null

    private fun deleteForever(item: PhotoItem, uris: List<Uri>) {
        if (Build.VERSION.SDK_INT < 29 && repository.isMediaStoreUri(item.uri) && !canWriteStorage()) {
            afterPermission = { deleteForever(item, uris) }
            requestPermissions(arrayOf(Manifest.permission.WRITE_EXTERNAL_STORAGE), REQUEST_WRITE_STORAGE)
            return
        }
        runOnExecutor {
            // The photo first; without it, its video stays as well.
            val ok = uris.all { repository.deleteDirect(it) }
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

    private fun canWriteStorage(): Boolean =
        checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED

    /** What goes on once writing to the storage is allowed, before API 29. */
    private var afterPermission: (() -> Unit)? = null

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQUEST_WRITE_STORAGE) return
        val action = afterPermission
        afterPermission = null
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) action?.invoke()
    }

    /**
     * Removes [uri] from the queue and rebuilds every pager page from
     * scratch (all positions shift).  Previously the holders were cleared
     * while the old page views stayed attached, so `ensurePages` never
     * recreated them and the pager went blank (review H1).
     */
    private fun removeFromList(uri: Uri, message: Int = R.string.delete_done) {
        val index = items.indexOfFirst { it.uri == uri }
        if (index < 0) {
            Toast.makeText(this, getString(message), Toast.LENGTH_SHORT).show()
            return
        }
        val wasCurrent = index == pager.currentItem
        items.removeAt(index)
        generation++
        pager.clearPages()
        for ((_, bmp) in pageBitmaps) if (bmp !in protectedBitmaps) bmp.recycle()
        pageBitmaps.clear(); pageInfos.clear(); fullLoaded.clear(); loading.clear(); unsaved.clear()
        if (items.isEmpty()) {
            finish()
            return
        }
        pager.pageCount = items.size
        pager.currentItem = when {
            wasCurrent -> index.coerceAtMost(items.lastIndex)
            index < pager.currentItem -> pager.currentItem - 1
            else -> pager.currentItem
        }
        strip.setItems(items.toList(), pager.currentItem)
        updateStrip()
        pager.ensurePages()
        onPageChanged(pager.currentItem)
        Toast.makeText(this, getString(message), Toast.LENGTH_SHORT).show()
    }

    @Deprecated("System delete confirmation result")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQUEST_DELETE_MEDIA) {
            val uri = deleting
            deleting = null
            if (resultCode == RESULT_OK && uri != null) removeFromList(uri, R.string.moved_to_deleted)
        }
    }

    private fun showMoreMenu() {
        // Only what works for this item and this list.
        val options = mutableListOf<Pair<Int, () -> Unit>>(R.string.save_copy to ::saveCopy)
        if (pageHolders[pager.currentItem]?.clip != null) {
            options.add(R.string.motion_save_video to { saveMotionPart(video = true) })
            options.add(R.string.motion_save_still to { saveMotionPart(video = false) })
        }
        if (currentItem()?.isVideo == false) options.add(R.string.set_wallpaper to ::setWallpaper)
        if (items.size > 1) options.add(R.string.slideshow_start to ::startSlideshow)
        AlertDialog.Builder(this)
            .setItems(options.map { getString(it.first) }.toTypedArray()) { _, which -> options[which].second() }
            .setNegativeButton(getString(R.string.close), null)
            .show()
    }

    private fun startSlideshow() {
        if (items.size < 2) return
        slideshowOn = true
        rootView.keepScreenOn = true
        if (chromeVisible) toggleChrome()
        mainHandler.removeCallbacks(slideshowRunnable)
        slideShownMs = 0L
        mainHandler.postDelayed(slideshowRunnable, SLIDE_MS)
    }

    private fun stopSlideshow() {
        slideshowOn = false
        if (::rootView.isInitialized) rootView.keepScreenOn = false
        mainHandler.removeCallbacks(slideshowRunnable)
    }

    // ------------------------------------------------------------------
    // Share / save / wallpaper (bitmap captured + protected in flight)

    /** Opens the iPhone-Photos-style share sheet for the current item. */
    private fun showShareDialog() {
        val item = currentItem() ?: return
        stopSlideshow()
        if (item.isVideo) {
            openShareSheet(item, null)
        } else {
            withFullPhoto { openShareSheet(item, currentBitmap()) }
        }
    }

    private fun openShareSheet(item: PhotoItem, bitmap: Bitmap?) {
        // The photos around this one can be added; the sheet has a card for each.
        val from = (pager.currentItem - SHARE_NEIGHBOURS).coerceAtLeast(0)
        val to = (pager.currentItem + SHARE_NEIGHBOURS + 1).coerceAtMost(items.size)
        bitmap?.let { protectedBitmaps.add(it) }
        ShareSheet(
            this,
            items.subList(from, to).toList(),
            setOf(item.uri.toString()),
            thumbLoader,
            bitmap,
            item,
        ) {
            bitmap?.let { releaseProtected(it) }
        }.show()
    }

    /** A copy of the file as it is, or of the edited picture if there is one. */
    private fun saveCopy() {
        val item = currentItem() ?: return
        val edited = if (pager.currentItem in unsaved) currentBitmap() else null
        save(item, edited, "_copy") {}
    }

    /**
     * Saves [item], or [edited] in its place, as a new file in the media
     * library, and calls [done] on the main thread with its URI or null.
     */
    private fun save(item: PhotoItem, edited: Bitmap?, suffix: String, done: (Uri?) -> Unit) {
        edited?.let { protectedBitmaps.add(it) }
        val edit = unsavedEdits[pager.currentItem].takeIf { edited != null }
        saveNew({ saver ->
            if (edited != null) saver.savePhoto(edited, item, suffix, edit) else saver.copy(item, suffix)
        }) { uri ->
            edited?.let { releaseProtected(it) }
            if (!isDestroyed) done(uri)
        }
    }

    /** Runs [write] in the background, says how it went, and calls [done]. */
    private fun saveNew(write: (MediaSaver) -> Uri, done: (Uri?) -> Unit = {}) {
        if (Build.VERSION.SDK_INT < 29 && !canWriteStorage()) {
            afterPermission = { saveNew(write, done) }
            requestPermissions(arrayOf(Manifest.permission.WRITE_EXTERNAL_STORAGE), REQUEST_WRITE_STORAGE)
            return
        }
        val saver = MediaSaver(applicationContext)
        runOnExecutor {
            var full = false
            val uri = try {
                write(saver)
            } catch (e: Exception) {
                full = MediaSaver.isStorageFull(e)
                null
            } catch (_: OutOfMemoryError) {
                null
            }
            runOnUiThread {
                val message = when {
                    uri != null -> R.string.save_done
                    full -> R.string.save_no_space
                    else -> R.string.save_failed
                }
                Toast.makeText(applicationContext, getString(message), Toast.LENGTH_LONG).show()
                done(uri)
            }
        }
    }

    private fun setWallpaper() {
        if (currentItem()?.isVideo != false) return
        withFullPhoto { currentBitmap()?.let { applyWallpaper(it) } }
    }

    private fun applyWallpaper(bitmap: Bitmap) {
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
        // It may still be on a page, on screen or next to it.
        if (!isDestroyed && pageBitmaps.values.none { it === bitmap }) bitmap.recycle()
    }

    companion object {
        private const val TAG = "OcPhotos"
        private const val STATE_URI = "uri"
        const val EXTRA_URIS = "org.opencodecs.ocphotos.URIS"
        const val EXTRA_INDEX = "org.opencodecs.ocphotos.INDEX"
        const val EXTRA_QUEUE_STAMP = "org.opencodecs.ocphotos.QUEUE_STAMP"
        private const val REQUEST_WRITE_STORAGE = 1002
        private const val REQUEST_DELETE_MEDIA = 3001
        /** Longest edge of the edit preview base; Done re-renders the source beyond this. */
        private const val PREVIEW_MAX_PX = 1440
        /** Photos before and after the current one that the share sheet offers. */
        private const val SHARE_NEIGHBOURS = 15
        private const val SLIDE_MS = 3000L
        /** How much of a motion photo plays by itself. */
        private const val MOMENT_NS = 800_000_000L
    }
}
