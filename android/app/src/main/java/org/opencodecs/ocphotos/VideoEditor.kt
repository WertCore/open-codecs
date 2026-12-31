package org.opencodecs.ocphotos

import android.app.Activity
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.text.TextUtils
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.PopupMenu
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import org.opencodecs.ocphotos.editor.Adjustment
import org.opencodecs.ocphotos.editor.CropAspect
import org.opencodecs.ocphotos.editor.EditEngine
import org.opencodecs.ocphotos.editor.EditSliderView
import org.opencodecs.ocphotos.editor.EditState
import org.opencodecs.ocphotos.editor.PhotoFilter
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * iPhone-Photos-style video editor overlay (iOS 26 screenshot layout):
 *
 *  - top: Cancel / Done glass pills, then a speaker circle, the "VIDEO"
 *    title and an ellipsis menu;
 *  - centre: a large [RustVideoView] preview driven by the pure-Rust
 *    `oc-player` session (no platform video codec);
 *  - below the preview: the trim strip (thumbnails, dimmed outside the
 *    range, white bracket handles, white playhead), play/pause button
 *    and trim range / position readout;
 *  - bottom: a glass tool pill — Video (trim), Audio Mix (mute +
 *    preview volume), Adjust (13 sliders), Filters (10 presets) and
 *    Crop (Rotate / Flip / Aspect, no straighten for video).
 *
 * Every preview change is sent to the native player as the shared
 * 96-byte render config ([VideoEditConfig.encode]) and Done hands the
 * final config to the pure-Rust [VideoExportNative] background export
 * (lossless MP4 remux when only trim/mute changed, otherwise HEVC
 * re-encode via `oc-hevc-enc` with copied AAC audio).  The exported
 * file is published to `Movies/OpenCodecs` through MediaStore.
 */
class VideoEditor(
    private val activity: Activity,
    host: ViewGroup,
    private val item: PhotoItem,
    private val onClosed: (savedUri: Uri?) -> Unit,
) {
    private enum class Tool(val labelRes: Int, val glyph: Int) {
        VIDEO(R.string.video_tool_video, Glyphs.VIDEO),
        AUDIO(R.string.video_tool_audio, Glyphs.AUDIO_MIX),
        ADJUST(R.string.edit_adjust, Glyphs.ADJUST),
        FILTERS(R.string.edit_filters, Glyphs.FILTERS),
        CROP(R.string.edit_crop, Glyphs.CROP),
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val workExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "video-editor-prep").apply { isDaemon = true }
    }
    private val thumbsExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "video-editor-thumbs").apply { isDaemon = true }
    }
    private val saveExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "video-editor-save").apply { isDaemon = true }
    }

    @Volatile private var closed = false
    private var localPath: String? = null
    private var durationNs = 0L
    private var ready = false
    private var config = VideoEditConfig()
    private var volume = 1f
    private var tool = Tool.VIDEO
    private var adjustment = Adjustment.EXPOSURE
    private var aspectChooserOpen = false

    private var exportHandle = 0L
    private var exporting = false
    private var cancelRequested = false
    private var outFile: File? = null

    // Decoded media for the filter carousel (kept until close).
    private var filterSource: Bitmap? = null
    private var filterThumbSource: Bitmap? = null
    private val filterThumbs = HashMap<PhotoFilter, Bitmap>()
    private val filterViews = HashMap<PhotoFilter, LinearLayout>()
    private val filterThumbViews = HashMap<PhotoFilter, android.widget.ImageView>()
    private var filterScroll: HorizontalScrollView? = null
    private var filterSlider: EditSliderView? = null

    // Adjust carousel state.
    private var adjustScroll: HorizontalScrollView? = null
    private var adjustRow: LinearLayout? = null
    private var adjustSlider: EditSliderView? = null
    private var adjustSnapping = false
    private var adjustSettle: Runnable? = null
    private val adjustNames = HashMap<Adjustment, TextView>()

    // Crop control views.
    private var aspectButton: TextView? = null
    private var aspectRow: LinearLayout? = null
    private val aspectChips = HashMap<CropAspect, TextView>()

    // Views.
    private lateinit var overlay: FrameLayout
    private lateinit var stage: FrameLayout
    private lateinit var rustVideo: RustVideoView
    private lateinit var loading: ProgressBar
    private lateinit var errorText: TextView
    private lateinit var strip: TrimStripView
    private lateinit var playButton: FrameLayout
    private lateinit var playGlyph: GlyphView
    private lateinit var timeLabel: TextView
    private lateinit var speakerButton: FrameLayout
    private lateinit var speakerGlyph: GlyphView
    private lateinit var moreButton: FrameLayout
    private lateinit var topBar: LinearLayout
    private lateinit var bottomWrapper: FrameLayout
    private lateinit var controlsHost: FrameLayout
    private val toolButtons = HashMap<Tool, LinearLayout>()
    private lateinit var exportOverlay: FrameLayout
    private lateinit var exportText: TextView
    private lateinit var exportBar: ProgressBar
    private var renderPending: Runnable? = null

    init {
        buildOverlay()
        host.addView(overlay)
        prepareMedia()
    }

    // ------------------------------------------------------------------
    // Public lifecycle hooks

    /** Back / Cancel: cancels a running export, otherwise closes. */
    fun onBackPressed() {
        if (closed) return
        if (exporting) cancelExport() else closeInternal(null)
    }

    fun onPause() {
        if (!closed) rustVideo.pauseForLifecycle()
    }

    fun onResume() {
        if (!closed) rustVideo.resumeFromLifecycle()
    }

    /** Activity teardown: releases everything without notifying the host. */
    fun destroy() {
        closeInternal(null, notify = false)
    }

    // ------------------------------------------------------------------
    // Layout

    private fun dp(value: Int): Int = Ui.dp(activity, value)

    private fun str(id: Int, vararg args: Any): String = activity.getString(id, *args)

    private fun buildOverlay() {
        overlay = FrameLayout(activity).apply {
            setBackgroundColor(Color.BLACK)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            isClickable = true
        }
        overlay.addView(buildStage())

        topBar = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP,
            )
        }
        // Row 1: Cancel / Done glass pills.
        val actionRow = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        val cancel = topPill(str(R.string.cancel), bold = false) {
            if (exporting) cancelExport() else closeInternal(null)
        }
        actionRow.addView(
            cancel,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.START or Gravity.CENTER_VERTICAL,
            ).apply { leftMargin = dp(12); topMargin = dp(8); bottomMargin = dp(8) },
        )
        val done = topPill(str(R.string.done), bold = true) { beginExport() }
        actionRow.addView(
            done,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.END or Gravity.CENTER_VERTICAL,
            ).apply { rightMargin = dp(12); topMargin = dp(8); bottomMargin = dp(8) },
        )
        topBar.addView(actionRow)

        // Row 2: speaker circle, "VIDEO" title, ellipsis circle.
        val headerRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { setPadding(dp(16), dp(2), dp(16), dp(8)) }
        }
        speakerButton = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(dp(44), dp(44))
            background = Ui.glassDark(activity, 22f)
            contentDescription = str(R.string.video_audio_mute)
            addView(GlyphView(activity, Glyphs.SPEAKER).apply {
                tag = "glyph"
                color = Color.WHITE
                layoutParams = FrameLayout.LayoutParams(dp(22), dp(22), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
            setOnClickListener { toggleMute() }
        }
        speakerGlyph = speakerButton.findViewWithTag("glyph")
        headerRow.addView(speakerButton)
        val title = TextView(activity).apply {
            text = str(R.string.video_editor_title)
            textSize = 13f
            letterSpacing = 0.18f
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            setTextColor(Color.WHITE)
            includeFontPadding = false
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                leftMargin = dp(10)
                rightMargin = dp(10)
            }
        }
        headerRow.addView(title)
        moreButton = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(dp(44), dp(44))
            background = Ui.glassDark(activity, 22f)
            contentDescription = str(R.string.more)
            addView(GlyphView(activity, Glyphs.MORE).apply {
                color = Color.WHITE
                layoutParams = FrameLayout.LayoutParams(dp(22), dp(22), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
            setOnClickListener { showMoreMenu(this) }
        }
        headerRow.addView(moreButton)
        topBar.addView(headerRow)
        overlay.addView(topBar)

        // Bottom: tool controls + glass tool pill.
        bottomWrapper = FrameLayout(activity).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM,
            )
        }
        val bottomPanel = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        controlsHost = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            minimumHeight = dp(104)
        }
        bottomPanel.addView(controlsHost)
        bottomPanel.addView(buildToolPill())
        bottomWrapper.addView(bottomPanel)
        overlay.addView(bottomWrapper)
        // Keep the trim strip pinned just above whatever height the active
        // tool's controls actually occupy, so tall trays (Filters, Crop with
        // aspect chips) never overlap the strip or the time readout.
        bottomWrapper.addOnLayoutChangeListener { _, _, top, _, bottom, _, _, _, _ ->
            val desired = (bottom - top) + dp(6)
            if (stage.paddingBottom != desired) {
                stage.setPadding(stage.paddingLeft, stage.paddingTop, stage.paddingRight, desired)
            }
        }

        buildExportOverlay()
        overlay.addView(exportOverlay)
        Ui.padForBars(topBar, padTop = true)
        Ui.padForBars(bottomWrapper, padBottom = true)
    }

    private fun buildStage(): FrameLayout {
        stage = FrameLayout(activity).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            setBackgroundColor(Color.BLACK)
            // Below the two-row top bar (Cancel/Done pills + speaker/title/More).
            setPadding(0, dp(120), 0, dp(190))
        }
        rustVideo = RustVideoView(activity).apply {
            visibility = View.INVISIBLE
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.CENTER,
            ).apply {
                // Leave the trim strip + time readout their own band below the
                // preview so tall tool trays never push the video under them.
                bottomMargin = dp(22)
            }
            onSingleTap = { rustVideo.togglePlay() }
        }
        rustVideo.onProgress = { ns ->
            if (!closed) strip.setPlayhead(ns)
        }
        rustVideo.onPlayStateChanged = { playing -> updatePlayGlyph(playing) }
        rustVideo.onError = { message ->
            if (!closed) {
                errorText.text = message
                errorText.visibility = View.VISIBLE
            }
        }
        stage.addView(rustVideo)

        // Trim strip sits just below the preview, above the tool controls.
        val trimBlock = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM,
            )
        }
        val trimRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12), 0, dp(12), 0)
        }
        playButton = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(dp(40), dp(40)).apply { rightMargin = dp(6) }
            background = Ui.glassDark(activity, 20f)
            contentDescription = str(R.string.video_play)
            addView(GlyphView(activity, Glyphs.PAUSE).apply {
                tag = "glyph"
                color = Color.WHITE
                layoutParams = FrameLayout.LayoutParams(dp(20), dp(20), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
            setOnClickListener { rustVideo.togglePlay() }
        }
        playGlyph = playButton.findViewWithTag("glyph")
        trimRow.addView(playButton)
        strip = TrimStripView(activity).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { width = 0 }
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            onTrimChanged = { start, end ->
                config = config.copy(trimStartNs = start, trimEndNs = end)
                updateTimeLabel()
            }
            onTrimCommitted = {
                // Restart playback inside the new range with the new pixels.
                scheduleRender(immediate = true)
            }
            onScrubStart = { rustVideo.setSeeking(true) }
            onScrub = { ns -> rustVideo.seekTo(ns) }
            onScrubEnd = { rustVideo.setSeeking(false) }
        }
        trimRow.addView(strip)
        trimBlock.addView(trimRow)
        timeLabel = TextView(activity).apply {
            textSize = 11f
            setTextColor(0xB3FFFFFF.toInt())
            gravity = Gravity.CENTER
            includeFontPadding = false
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(2); bottomMargin = dp(8) }
        }
        trimBlock.addView(timeLabel)
        stage.addView(trimBlock)

        loading = ProgressBar(activity).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER,
            )
            contentDescription = str(R.string.loading)
        }
        stage.addView(loading)
        errorText = TextView(activity).apply {
            textSize = 13f
            setTextColor(0xFFFFFFFF.toInt())
            gravity = Gravity.CENTER
            setPadding(dp(24), 0, dp(24), 0)
            visibility = View.GONE
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER,
            )
        }
        stage.addView(errorText)
        return stage
    }

    private fun buildToolPill(): LinearLayout {
        val pill = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            background = Ui.glassDark(activity, 28f)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                leftMargin = dp(10)
                rightMargin = dp(10)
                bottomMargin = dp(8)
            }
            setPadding(dp(4), dp(4), dp(4), dp(4))
        }
        toolButtons.clear()
        for (t in Tool.values()) {
            val entry = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                setPadding(dp(2), dp(4), dp(2), dp(4))
                contentDescription = str(t.labelRes)
                isClickable = true
                setOnClickListener {
                    if (exporting || tool == t) return@setOnClickListener
                    tool = t
                    aspectChooserOpen = false
                    syncToolStrip()
                    rebuildControls()
                }
                Ui.pressFeedback(this)
            }
            val circle = FrameLayout(activity).apply {
                layoutParams = LinearLayout.LayoutParams(dp(34), dp(34))
                background = GradientDrawable().apply {
                    shape = GradientDrawable.OVAL
                    setColor(Color.TRANSPARENT)
                }
                addView(GlyphView(activity, t.glyph).apply {
                    tag = "glyph"
                    layoutParams = FrameLayout.LayoutParams(dp(20), dp(20), Gravity.CENTER)
                })
            }
            val label = TextView(activity).apply {
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = dp(2) }
                text = str(t.labelRes)
                textSize = 10f
                gravity = Gravity.CENTER
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            }
            entry.addView(circle)
            entry.addView(label)
            pill.addView(entry)
            toolButtons[t] = entry
        }
        return pill
    }

    private fun buildExportOverlay() {
        exportOverlay = FrameLayout(activity).apply {
            background = ColorDrawable(0xB3000000.toInt())
            visibility = View.GONE
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            isClickable = true
        }
        val panel = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER,
            )
            setPadding(dp(24), dp(20), dp(24), dp(20))
            background = Ui.glassDark(activity, 20f)
        }
        exportText = TextView(activity).apply {
            textSize = 14f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
            text = str(R.string.video_exporting)
        }
        panel.addView(exportText)
        exportBar = ProgressBar(
            activity, null, android.R.attr.progressBarStyleHorizontal,
        ).apply {
            max = 1000
            progress = 0
            layoutParams = LinearLayout.LayoutParams(dp(200), dp(26)).apply {
                topMargin = dp(10)
            }
            progressTintList = android.content.res.ColorStateList.valueOf(Color.WHITE)
        }
        panel.addView(exportBar)
        val cancelExportButton = TextView(activity).apply {
            text = str(R.string.cancel)
            textSize = 14f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
            setPadding(dp(18), dp(8), dp(18), dp(8))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(12) }
            background = Ui.glass(activity, 16f)
            isClickable = true
            Ui.pressFeedback(this)
            setOnClickListener { cancelExport() }
        }
        panel.addView(cancelExportButton)
        exportOverlay.addView(panel)
    }

    private fun topPill(label: String, bold: Boolean, onClick: () -> Unit): TextView =
        TextView(activity).apply {
            text = label
            textSize = 15f
            gravity = Gravity.CENTER
            setTextColor(Color.WHITE)
            typeface = if (bold) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            includeFontPadding = false
            setPadding(dp(16), 0, dp(16), 0)
            minHeight = dp(44)
            background = Ui.glassDark(activity, 22f)
            isClickable = true
            Ui.pressFeedback(this)
            setOnClickListener { onClick() }
        }

    // ------------------------------------------------------------------
    // Media preparation, playback and thumbnails

    private fun prepareMedia() {
        loading.visibility = View.VISIBLE
        updateSpeakerGlyph()
        workExecutor.execute {
            val source = resolveLocalPath()
            if (closed) {
                cleanupCopy(source)
                return@execute
            }
            if (source == null) {
                mainHandler.post {
                    if (closed) return@post
                    loading.visibility = View.GONE
                    showError(str(R.string.unsupported_image))
                }
                return@execute
            }
            val native = PlaybackNative()
            var handle = 0L
            var info: PlaybackInfo? = null
            var failure: String? = null
            try {
                handle = native.openPath(source)
                if (handle == 0L) {
                    failure = "open failed"
                } else {
                    info = PlaybackNative.parseInfo(native.info(handle))
                }
            } catch (e: Throwable) {
                failure = e.message ?: e.javaClass.simpleName
            }
            val openedHandle = handle
            val openedInfo = info
            val err = failure
            mainHandler.post {
                if (closed) {
                    if (openedHandle != 0L) runCatching { native.close(openedHandle) }
                    cleanupCopy(source)
                    return@post
                }
                if (openedHandle == 0L || openedInfo == null) {
                    cleanupCopy(source)
                    loading.visibility = View.GONE
                    showError(err ?: str(R.string.unsupported_image))
                } else {
                    localPath = source
                    startPlayback(native, openedHandle, openedInfo, source)
                }
            }
        }
    }

    /** Local file path for the source; content URIs are copied into cache. */
    private fun resolveLocalPath(): String? {
        if (item.uri.scheme == "file") {
            val path = item.uri.path
            if (!path.isNullOrBlank() && File(path).canRead()) return path
        }
        // MediaStore rows and file:// URIs that are not directly readable can
        // sometimes be opened with the file descriptor instead of a copy.
        if (item.uri.scheme == "content") {
            val cached = mediaStoreCachePath()
            if (cached != null) return cached
        }
        val cacheDir = activity.cacheDir
        val ext = item.name.substringAfterLast('.', "mp4").lowercase(Locale.US)
            .takeIf { it.matches(Regex("[a-z0-9]{1,5}")) } ?: "mp4"
        val copy = File(cacheDir, "video-edit-src-${System.currentTimeMillis()}.$ext")
        return try {
            val input = activity.contentResolver.openInputStream(item.uri) ?: return null
            input.use { ins ->
                copy.outputStream().use { out -> ins.copyTo(out, 64 * 1024) }
            }
            copy.absolutePath
        } catch (_: Throwable) {
            runCatching { copy.delete() }
            null
        }
    }

    /**
     * For MediaStore video rows on API 29+ the DATA column is a real path in
     * shared storage that the app can read directly with `READ_MEDIA_VIDEO`;
     * using it avoids copying a large video before every edit.
     */
    private fun mediaStoreCachePath(): String? {
        if (Build.VERSION.SDK_INT < 29) return null
        return try {
            activity.contentResolver.query(
                item.uri,
                arrayOf(MediaStore.MediaColumns.DATA),
                null,
                null,
                null,
            )?.use { cursor ->
                if (!cursor.moveToFirst()) return@use null
                val path = cursor.getString(0)
                if (!path.isNullOrBlank() && File(path).canRead()) path else null
            }
        } catch (_: Throwable) {
            null
        }
    }

    /** Deletes [source] only when it is our cache copy, never the original. */
    private fun cleanupCopy(source: String?) {
        if (source != null && source.startsWith(activity.cacheDir.absolutePath)) {
            runCatching { File(source).delete() }
        }
    }

    private fun startPlayback(
        native: PlaybackNative,
        playerHandle: Long,
        info: PlaybackInfo,
        local: String,
    ) {
        durationNs = info.durationNs.coerceAtLeast(1L)
        config = config.copy(trimStartNs = 0L, trimEndNs = durationNs)
        strip.setTrimRange(0L, durationNs, durationNs)
        updateTimeLabel()
        loading.visibility = View.GONE
        errorText.visibility = View.GONE
        rustVideo.visibility = View.VISIBLE
        rustVideo.start(native, playerHandle, info, playNow = true, loop = true)
        ready = true
        applyRenderNow()
        applyVolume()
        updatePlayGlyph(true)
        rebuildControls()
        syncToolStrip()
        val path = localPath ?: local
        startThumbnails(path)
    }

    private fun showError(message: String) {
        errorText.text = message
        errorText.visibility = View.VISIBLE
        Toast.makeText(activity, str(R.string.video_export_failed), Toast.LENGTH_SHORT).show()
    }

    private fun startThumbnails(path: String) {
        val total = durationNs
        thumbsExecutor.execute {
            val tiles = ArrayList<Bitmap>()
            var still: Bitmap? = null
            val native = PlaybackNative()
            var handle = 0L
            try {
                handle = native.openPath(path)
                if (handle != 0L && total > 0L) {
                    val count = THUMB_COUNT
                    for (i in 0 until count) {
                        if (closed) break
                        val t = (total.toDouble() * (i + 0.5) / count).toLong()
                        if (t > 0L) runCatching { native.seek(handle, t) }
                        val packet = runCatching {
                            native.nextVideoPacket(handle, PlaybackNative.FORMAT_RGBA, THUMB_PX)
                        }.getOrNull() ?: continue
                        packetToBitmap(packet)?.let { tiles.add(it) }
                    }
                }
            } catch (_: Throwable) {
                // Partial filmstrip is fine.
            } finally {
                if (handle != 0L) runCatching { native.close(handle) }
            }
            if (!closed && total > 0L) {
                var h2 = 0L
                try {
                    h2 = native.openPath(path)
                    if (h2 != 0L) {
                        val packet = runCatching {
                            native.nextVideoPacket(h2, PlaybackNative.FORMAT_RGBA, FILTER_SRC_PX)
                        }.getOrNull()
                        still = packet?.let { packetToBitmap(it) }
                    }
                } catch (_: Throwable) {
                    // Filters fall back to the first tile.
                } finally {
                    if (h2 != 0L) runCatching { native.close(h2) }
                }
            }
            mainHandler.post {
                if (closed) {
                    for (bmp in tiles) bmp.recycle()
                    still?.recycle()
                    return@post
                }
                if (still != null) filterSource = still
                strip.setTiles(tiles)
                if (tool == Tool.FILTERS) rebuildControls()
            }
        }
    }

    private fun packetToBitmap(packet: VideoPacket): Bitmap? {
        if (packet.format != PlaybackNative.FORMAT_RGBA || packet.width <= 0 || packet.height <= 0) return null
        if (packet.pixels.size < packet.width * packet.height * 4) return null
        return try {
            val bmp = Bitmap.createBitmap(packet.width, packet.height, Bitmap.Config.ARGB_8888)
            bmp.copyPixelsFromBuffer(ByteBuffer.wrap(packet.pixels))
            bmp
        } catch (_: Throwable) {
            null
        }
    }

    private fun updatePlayGlyph(playing: Boolean) {
        if (!::playGlyph.isInitialized) return
        playGlyph.which = if (playing) Glyphs.PAUSE else Glyphs.PLAY
        playButton.contentDescription = str(if (playing) R.string.video_pause else R.string.video_play)
    }

    // ------------------------------------------------------------------
    // Preview application

    private fun scheduleRender(immediate: Boolean = true) {
        if (closed) return
        renderPending?.let { mainHandler.removeCallbacks(it) }
        if (immediate) {
            renderPending = null
            applyRenderNow()
            return
        }
        val run = Runnable {
            renderPending = null
            applyRenderNow()
        }
        renderPending = run
        mainHandler.postDelayed(run, 45L)
    }

    private fun applyRenderNow() {
        if (closed || !ready) return
        val live = config.copy(
            trimStartNs = strip.trimStartNs,
            trimEndNs = strip.trimEndNs,
        )
        config = live
        rustVideo.setRender(live.encode(PREVIEW_MAX_DIM))
    }

    private fun applyVolume() {
        if (closed || !ready) return
        rustVideo.setVolume(if (config.mute) 0f else volume)
    }

    private fun toggleMute() {
        if (exporting) return
        config = config.copy(mute = !config.mute)
        updateSpeakerGlyph()
        applyVolume()
        if (tool == Tool.AUDIO) rebuildControls()
    }

    private fun updateSpeakerGlyph() {
        speakerGlyph.which = if (config.mute) Glyphs.SPEAKER_MUTE else Glyphs.SPEAKER
        speakerGlyph.color = if (config.mute) 0x80FFFFFF.toInt() else Color.WHITE
        speakerButton.contentDescription = str(if (config.mute) R.string.video_audio_mute else R.string.video_audio_volume)
    }

    private fun showMoreMenu(anchor: View) {
        if (exporting) return
        val popup = PopupMenu(activity, anchor)
        popup.menu.add(0, 1, 0, str(R.string.revert))
        popup.setOnMenuItemClickListener {
            resetAll()
            true
        }
        popup.show()
    }

    private fun resetAll() {
        if (exporting) return
        config = VideoEditConfig(trimStartNs = 0L, trimEndNs = durationNs)
        volume = 1f
        adjustment = Adjustment.EXPOSURE
        aspectChooserOpen = false
        if (durationNs > 0L) strip.setTrimRange(0L, durationNs, durationNs)
        strip.setPlayhead(0L)
        updateSpeedState()
        updateTimeLabel()
        applyVolume()
        scheduleRender(immediate = true)
        rebuildControls()
    }

    private fun updateSpeedState() {
        updateSpeakerGlyph()
    }

    // ------------------------------------------------------------------
    // Tool strip + controls

    private fun syncToolStrip() {
        for ((t, entry) in toolButtons) {
            val selected = t == tool
            val circle = entry.getChildAt(0) as? FrameLayout ?: continue
            circle.background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(if (selected) Color.WHITE else Color.TRANSPARENT)
            }
            circle.findViewWithTag<GlyphView>("glyph")?.let { glyph ->
                glyph.color = if (selected) Color.BLACK else Color.WHITE
            }
            (entry.getChildAt(1) as? TextView)?.let { label ->
                label.setTextColor(if (selected) Color.WHITE else 0xB3FFFFFF.toInt())
                label.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            }
            entry.isSelected = selected
        }
    }

    private fun rebuildControls() {
        if (!exporting) {
            // No-op guard used by callers that rebuild from background posts.
        }
        val host = controlsHost
        host.removeAllViews()
        adjustNames.clear()
        adjustScroll = null
        adjustRow = null
        adjustSlider = null
        filterViews.clear()
        filterThumbViews.clear()
        filterScroll = null
        filterSlider = null
        aspectButton = null
        aspectRow = null
        aspectChips.clear()

        val content = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER_VERTICAL,
            )
            setPadding(0, dp(4), 0, dp(6))
        }
        when (tool) {
            Tool.VIDEO -> buildVideoControls(content)
            Tool.AUDIO -> buildAudioControls(content)
            Tool.ADJUST -> buildAdjustControls(content)
            Tool.FILTERS -> buildFilterControls(content)
            Tool.CROP -> buildCropControls(content)
        }
        host.addView(content)
    }

    // ---- Video (trim) tool: just a position/range readout; the strip is always visible ----

    private fun buildVideoControls(parent: LinearLayout) {
        val hint = TextView(activity).apply {
            text = str(R.string.video_trim)
            textSize = 11f
            setTextColor(0xB3FFFFFF.toInt())
            gravity = Gravity.CENTER
            includeFontPadding = false
        }
        parent.addView(hint)
    }

    // ---- Audio Mix: mute toggle + preview volume slider ----

    private fun buildAudioControls(parent: LinearLayout) {
        val muteRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        val muted = config.mute
        val mutePill = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(dp(14), dp(7), dp(16), dp(7))
            isClickable = true
            contentDescription = str(R.string.video_audio_mute)
            background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(18).toFloat()
                setColor(if (muted) Color.WHITE else 0x1FFFFFFF)
            }
            addView(GlyphView(activity, if (muted) Glyphs.SPEAKER_MUTE else Glyphs.SPEAKER).apply {
                color = if (muted) Color.BLACK else Color.WHITE
                layoutParams = LinearLayout.LayoutParams(dp(18), dp(18)).apply { rightMargin = dp(6) }
            })
            addView(TextView(activity).apply {
                text = str(R.string.video_audio_mute)
                textSize = 13f
                setTextColor(if (muted) Color.BLACK else Color.WHITE)
                typeface = if (muted) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            })
            Ui.pressFeedback(this)
            setOnClickListener { toggleMute() }
        }
        muteRow.addView(mutePill)
        parent.addView(muteRow)

        val slider = EditSliderView(activity).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(2) }
            setPadding(dp(16), 0, dp(16), 0)
            contentDescription = str(R.string.video_audio_volume)
            configure(
                min = 0f,
                max = 1f,
                defaultValue = 1f,
                value = if (config.mute) 0f else volume,
                step = 0.01f,
                formatter = { v -> "${(v * 100f).roundToInt()}%" },
            )
            isEnabled = !config.mute
            alpha = if (config.mute) 0.4f else 1f
            onValueChanged = { value ->
                volume = value
                applyVolume()
            }
            onValueCommitted = { _ -> applyVolume() }
        }
        parent.addView(slider)

        val note = TextView(activity).apply {
            text = str(R.string.video_audio_export_note)
            textSize = 10f
            setTextColor(0x99FFFFFF.toInt())
            gravity = Gravity.CENTER
            includeFontPadding = false
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(2) }
        }
        parent.addView(note)
    }

    // ---- Adjust: centered name carousel + ruler slider ----

    private fun adjustmentItemWidth(): Int = dp(104)

    private fun buildAdjustControls(parent: LinearLayout) {
        val adjustments = Adjustment.values()
        val itemW = adjustmentItemWidth()
        val screenW = activity.resources.displayMetrics.widthPixels
        val sidePad = ((screenW - itemW) / 2).coerceAtLeast(0)
        val itemH = dp(40)
        val row = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(sidePad, 0, sidePad, 0)
        }
        for (adj in adjustments) {
            val name = TextView(activity).apply {
                text = adj.label
                textSize = 13.5f
                gravity = Gravity.CENTER
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                layoutParams = LinearLayout.LayoutParams(itemW, itemH)
                isClickable = true
                contentDescription = adj.label
                setOnClickListener { if (!exporting) onAdjustmentTapped(adj) }
            }
            adjustNames[adj] = name
            row.addView(name)
        }
        val scroll = HorizontalScrollView(activity).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = View.OVER_SCROLL_NEVER
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, itemH)
            addView(row)
            setOnScrollChangeListener { _, scrollX, _, _, _ ->
                if (adjustSnapping) return@setOnScrollChangeListener
                val idx = ((scrollX + itemW / 2) / itemW).coerceIn(0, adjustments.lastIndex)
                val adj = adjustments[idx]
                if (adj != adjustment) {
                    adjustment = adj
                    syncAdjustSelection()
                    configureAdjustSlider()
                }
            }
            setOnTouchListener { _, event ->
                if (event.actionMasked == MotionEvent.ACTION_DOWN) {
                    adjustSnapping = false
                    adjustSettle?.let { mainHandler.removeCallbacks(it) }
                    adjustSettle = null
                    if (event.x < width * 0.14f) {
                        onAdjustmentTapped(if (adjustment.ordinal > 0) adjustments[adjustment.ordinal - 1] else adjustment)
                    } else if (event.x > width * 0.86f) {
                        onAdjustmentTapped(if (adjustment.ordinal < adjustments.lastIndex) adjustments[adjustment.ordinal + 1] else adjustment)
                    }
                }
                false
            }
        }
        adjustScroll = scroll
        adjustRow = row
        parent.addView(scroll)

        val slider = EditSliderView(activity).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(2) }
            setPadding(dp(16), 0, dp(16), 0)
            onValueChanged = { value ->
                config = config.copy(
                    adjustments = config.adjustments + (adjustment to value),
                )
                scheduleRender(immediate = false)
            }
            onValueCommitted = { _ -> scheduleRender(immediate = true) }
        }
        adjustSlider = slider
        parent.addView(slider)
        syncAdjustSelection()
        configureAdjustSlider()
        val startX = adjustment.ordinal * itemW
        scroll.post { scroll.scrollTo(startX, 0) }
    }

    private fun onAdjustmentTapped(adj: Adjustment) {
        if (adj == adjustment) return
        adjustment = adj
        syncAdjustSelection()
        configureAdjustSlider()
        val target = adj.ordinal * adjustmentItemWidth()
        adjustSnapping = true
        adjustSettle?.let { mainHandler.removeCallbacks(it) }
        val settle = Runnable {
            adjustSnapping = false
            adjustSettle = null
            adjustScroll?.scrollTo(target, 0)
        }
        adjustSettle = settle
        mainHandler.postDelayed(settle, 320)
        adjustScroll?.smoothScrollTo(target, 0)
    }

    private fun syncAdjustSelection() {
        for ((adj, name) in adjustNames) {
            val selected = adj == adjustment
            name.setTextColor(if (selected) Color.WHITE else 0x99FFFFFF.toInt())
            name.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            name.isSelected = selected
        }
    }

    private fun configureAdjustSlider() {
        val slider = adjustSlider ?: return
        val adj = adjustment
        slider.contentDescription = adj.label
        slider.configure(
            min = adj.min,
            max = adj.max,
            defaultValue = adj.defaultValue,
            value = config.adjustments[adj] ?: adj.defaultValue,
            step = 0.01f,
            formatter = { v ->
                if (Adjustment.isNeutral(v)) "0.00" else String.format(Locale.US, "%+.2f", v)
            },
        )
    }

    // ---- Filters: thumbnail carousel + strength slider ----

    private fun buildFilterControls(parent: LinearLayout) {
        val thumbSource = ensureFilterThumbSource()
        if (thumbSource == null) {
            val pending = TextView(activity).apply {
                text = str(R.string.loading)
                textSize = 12f
                setTextColor(0x99FFFFFF.toInt())
                gravity = Gravity.CENTER
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, dp(84),
                )
            }
            parent.addView(pending)
            return
        }
        val itemW = dp(76)
        val ringSize = dp(66)
        val thumbSize = dp(60)
        val row = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), 0, dp(8), 0)
        }
        for (filter in PhotoFilter.values()) {
            val thumb = filterThumbs.getOrPut(filter) {
                if (filter == PhotoFilter.ORIGINAL) {
                    thumbSource
                } else {
                    runCatching {
                        EditEngine.render(thumbSource, EditState(filter = filter, filterIntensity = 1f))
                    }.getOrNull() ?: thumbSource
                }
            }
            val ring = FrameLayout(activity).apply {
                layoutParams = LinearLayout.LayoutParams(ringSize, ringSize)
                setPadding(dp(3), dp(3), dp(3), dp(3))
                background = GradientDrawable().apply {
                    shape = GradientDrawable.RECTANGLE
                    cornerRadius = dp(9).toFloat()
                    setColor(Color.TRANSPARENT)
                }
            }
            val thumbView = android.widget.ImageView(activity).apply {
                layoutParams = FrameLayout.LayoutParams(thumbSize, thumbSize, Gravity.CENTER)
                scaleType = android.widget.ImageView.ScaleType.CENTER_CROP
                setImageBitmap(thumb)
                roundClip(7f)
            }
            ring.addView(thumbView)
            val label = TextView(activity).apply {
                text = filter.label
                textSize = 11f
                gravity = Gravity.CENTER
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                layoutParams = LinearLayout.LayoutParams(itemW, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(4)
                }
            }
            val entry = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(itemW, ViewGroup.LayoutParams.WRAP_CONTENT)
                setPadding(0, dp(2), 0, dp(2))
                contentDescription = filter.label
                isClickable = true
                setOnClickListener { if (!exporting) onFilterSelected(filter) }
                addView(ring)
                addView(label)
            }
            Ui.pressFeedback(entry)
            filterViews[filter] = entry
            filterThumbViews[filter] = thumbView
            row.addView(entry)
        }
        val scroll = HorizontalScrollView(activity).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = View.OVER_SCROLL_NEVER
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            addView(row)
        }
        filterScroll = scroll
        parent.addView(scroll)

        val slider = EditSliderView(activity).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(2) }
            setPadding(dp(16), 0, dp(16), 0)
            contentDescription = str(R.string.edit_filter_strength)
            configure(
                min = 0f,
                max = 1f,
                defaultValue = 1f,
                value = config.filterIntensity,
                step = 0f,
                formatter = { v -> "${(v * 100f).roundToInt()}%" },
            )
            onValueChanged = { value ->
                config = config.copy(filterIntensity = value)
                scheduleRender(immediate = false)
            }
            onValueCommitted = { _ -> scheduleRender(immediate = true) }
        }
        filterSlider = slider
        parent.addView(slider)
        syncFilterSelection()
    }

    /** Square 60dp source for the filter thumbnails, from the first decoded frame. */
    private fun ensureFilterThumbSource(): Bitmap? {
        filterThumbSource?.let { if (!it.isRecycled) return it }
        val src = filterSource ?: return null
        if (src.isRecycled || src.width <= 0 || src.height <= 0) return null
        val sizePx = dp(60).coerceAtLeast(48)
        return try {
            val side = min(src.width, src.height)
            val x = (src.width - side) / 2
            val y = (src.height - side) / 2
            val cropped = Bitmap.createBitmap(src, x, y, side, side)
            val small = Bitmap.createScaledBitmap(cropped, sizePx, sizePx, true)
            if (cropped !== small && cropped !== src) cropped.recycle()
            filterThumbSource = small
            small
        } catch (_: Throwable) {
            null
        }
    }

    private fun clearFilterThumbnails() {
        for (bmp in filterThumbs.values.toSet()) {
            if (bmp !== filterThumbSource && bmp !== filterSource && !bmp.isRecycled) bmp.recycle()
        }
        filterThumbs.clear()
        filterThumbViews.clear()
        filterViews.clear()
        filterThumbSource?.let { if (it !== filterSource && !it.isRecycled) it.recycle() }
        filterThumbSource = null
    }

    private fun onFilterSelected(filter: PhotoFilter) {
        if (config.filter == filter) return
        config = config.copy(filter = filter)
        syncFilterSelection()
        scheduleRender(immediate = true)
    }

    private fun syncFilterSelection() {
        for ((filter, entry) in filterViews) {
            val selected = filter == config.filter
            (entry.getChildAt(0) as? FrameLayout)?.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(9).toFloat()
                setColor(Color.TRANSPARENT)
                if (selected) setStroke(dp(2), Color.WHITE)
            }
            (entry.getChildAt(1) as? TextView)?.let { label ->
                label.setTextColor(if (selected) Color.WHITE else 0xB3FFFFFF.toInt())
                label.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            }
            entry.isSelected = selected
        }
        filterSlider?.let { slider ->
            // Keep the slider's space reserved for Original too, so picking a
            // filter does not jump the tray or the preview.
            slider.visibility = if (config.filter == PhotoFilter.ORIGINAL) View.INVISIBLE else View.VISIBLE
            slider.setValue(config.filterIntensity, notify = false)
        }
        val selectedView = filterViews[config.filter]
        val sv = filterScroll
        if (selectedView != null && sv != null) {
            sv.post {
                if (selectedView.left < sv.scrollX) {
                    sv.smoothScrollTo(selectedView.left, 0)
                } else if (selectedView.right > sv.scrollX + sv.width) {
                    sv.smoothScrollTo(selectedView.right - sv.width, 0)
                }
            }
        }
    }

    // ---- Crop: Rotate / Flip / Aspect row + ratio chips (no straighten for video) ----

    private fun buildCropControls(parent: LinearLayout) {
        val actions = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(6) }
            setPadding(dp(12), 0, dp(12), 0)
        }
        actions.addView(cropPill(Glyphs.ROTATE_LEFT, str(R.string.edit_rotate), str(R.string.edit_rotate)) {
            if (exporting) return@cropPill
            config = config.copy(quarterTurns = ((config.quarterTurns + 3) % 4 + 4) % 4)
            scheduleRender(immediate = true)
        })
        actions.addView(cropPill(Glyphs.FLIP, str(R.string.edit_flip), str(R.string.edit_flip)) {
            if (exporting) return@cropPill
            config = config.copy(flipHorizontal = !config.flipHorizontal)
            scheduleRender(immediate = true)
        })
        val aspectPill = cropPill(-1, aspectPillLabel(), str(R.string.edit_aspect)) {
            if (exporting) return@cropPill
            aspectChooserOpen = !aspectChooserOpen
            syncCropControls()
        }
        aspectButton = aspectPill.findViewWithTag("label")
        actions.addView(aspectPill)
        parent.addView(actions)

        val chipsRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(6) }
            setPadding(dp(12), 0, dp(12), 0)
        }
        for (aspect in CropAspect.values()) {
            val chip = TextView(activity).apply {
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
                    if (exporting) return@setOnClickListener
                    config = config.copy(aspect = aspect)
                    aspectChooserOpen = false
                    syncCropControls()
                    scheduleRender(immediate = true)
                }
            }
            aspectChips[aspect] = chip
            chipsRow.addView(chip)
        }
        aspectRow = chipsRow
        parent.addView(chipsRow)
        syncCropControls()
    }

    private fun cropPill(glyph: Int, label: String, description: String, onClick: () -> Unit): LinearLayout {
        val pill = LinearLayout(activity).apply {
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
            pill.addView(GlyphView(activity, glyph).apply {
                color = Color.WHITE
                layoutParams = LinearLayout.LayoutParams(dp(18), dp(18)).apply { rightMargin = dp(5) }
            })
        }
        pill.addView(TextView(activity).apply {
            tag = "label"
            text = label
            textSize = 12.5f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        })
        return pill
    }

    private fun aspectPillLabel(aspect: CropAspect = config.aspect): String =
        if (aspect == CropAspect.ORIGINAL) str(R.string.edit_aspect_short)
        else aspect.label

    private fun syncCropControls() {
        val aspectBtn = aspectButton
        if (aspectBtn != null) {
            aspectBtn.text = aspectPillLabel()
            val pill = aspectBtn.parent as? View
            val highlighted = config.aspect != CropAspect.ORIGINAL || aspectChooserOpen
            pill?.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(20).toFloat()
                setColor(if (highlighted) 0x33FFFFFF else 0x1FFFFFFF)
            }
            pill?.isSelected = highlighted
        }
        aspectRow?.visibility = if (aspectChooserOpen) View.VISIBLE else View.GONE
        for ((aspect, chip) in aspectChips) {
            val selected = aspect == config.aspect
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
    // Time readout

    private fun formatTime(ns: Long): String {
        val ms = (ns.coerceAtLeast(0L) / 1_000_000L)
        val totalSeconds = ms / 1000.0
        val minutes = (totalSeconds / 60.0).toInt()
        val seconds = totalSeconds - minutes * 60.0
        return String.format(Locale.US, "%d:%04.1f", minutes, seconds)
    }

    private fun updateTimeLabel() {
        if (!::timeLabel.isInitialized) return
        val start = strip.trimStartNs
        val end = if (strip.trimEndNs > start) strip.trimEndNs else durationNs
        timeLabel.text = "${formatTime(start)} – ${formatTime(end)}"
    }

    // ------------------------------------------------------------------
    // Export

    private fun beginExport() {
        if (exporting || !ready || closed) return
        val path = localPath ?: return
        val trimStart = strip.trimStartNs
        val trimEnd = strip.trimEndNs.coerceAtLeast(trimStart)
        val untouchedTrim = trimStart <= 0L && trimEnd >= durationNs
        val effectiveMute = config.mute || volume <= 0.001f
        val unchanged = !config.hasLook && !config.hasGeometry && untouchedTrim && !effectiveMute
        if (unchanged) {
            closeInternal(null)
            return
        }
        val payload = config.copy(
            mute = effectiveMute,
            trimStartNs = trimStart,
            trimEndNs = trimEnd,
        )
        val out = File(activity.cacheDir, "video-edit-export-${System.currentTimeMillis()}.mp4")
        val handle = try {
            exportClient.start(path, out.absolutePath, payload.encode(0))
        } catch (e: Throwable) {
            runCatching { out.delete() }
            Toast.makeText(activity, str(R.string.video_export_failed), Toast.LENGTH_LONG).show()
            return
        }
        if (handle == 0L) {
            runCatching { out.delete() }
            Toast.makeText(activity, str(R.string.video_export_failed), Toast.LENGTH_LONG).show()
            return
        }
        outFile = out
        exportHandle = handle
        exporting = true
        cancelRequested = false
        rustVideo.pause()
        exportText.text = str(R.string.video_exporting)
        exportBar.progress = 0
        exportOverlay.visibility = View.VISIBLE
        topBar.alpha = 0.35f
        bottomWrapper.alpha = 0.35f
        mainHandler.post(exportPoll)
    }

    private val exportClient = VideoExportNative()

    private val exportPoll = object : Runnable {
        override fun run() {
            if (closed) return
            val handle = exportHandle
            if (handle == 0L) return
            val p = try {
                exportClient.progress(handle)
            } catch (_: Throwable) {
                -1
            }
            when {
                p in 0..999 -> {
                    exportBar.progress = p
                    val percent = (p * 100) / 1000
                    exportText.text = if (cancelRequested) {
                        str(R.string.video_export_cancelled)
                    } else {
                        "${str(R.string.video_exporting)} $percent%"
                    }
                    mainHandler.postDelayed(this, 100L)
                }
                p >= 1000 -> {
                    releaseExportHandle()
                    val finishing = outFile
                    if (finishing == null) {
                        finishExportFailure(null)
                    } else {
                        exportText.text = str(R.string.video_exporting)
                        exportBar.progress = 1000
                        saveExecutor.execute {
                            val uri = try {
                                saveExportToMediaStore(finishing, exportBaseName())
                            } catch (_: Throwable) {
                                null
                            }
                            runCatching { finishing.delete() }
                            mainHandler.post {
                                if (closed) return@post
                                outFile = null
                                finishExportSuccess(uri)
                            }
                        }
                    }
                }
                else -> {
                    val message = try {
                        exportClient.error(handle)
                    } catch (_: Throwable) {
                        null
                    }
                    releaseExportHandle()
                    val wasCancelled = cancelRequested
                    finishExportFailure(if (wasCancelled) CANCELLED else message)
                }
            }
        }
    }

    private fun releaseExportHandle() {
        val h = exportHandle
        exportHandle = 0L
        if (h != 0L) {
            runCatching { exportClient.release(h) }
        }
    }

    private fun finishExportFailure(message: String?) {
        val cancelled = message == CANCELLED || cancelRequested
        exporting = false
        cancelRequested = false
        outFile?.let { runCatching { it.delete() } }
        outFile = null
        exportOverlay.visibility = View.GONE
        topBar.alpha = 1f
        bottomWrapper.alpha = 1f
        if (cancelled) {
            closeInternal(null)
            return
        }
        val detail = message?.takeIf { it.isNotBlank() }
        Toast.makeText(
            activity,
            if (detail != null) "${str(R.string.video_export_failed)} $detail" else str(R.string.video_export_failed),
            Toast.LENGTH_LONG,
        ).show()
    }

    private fun finishExportSuccess(uri: Uri?) {
        exporting = false
        cancelRequested = false
        exportOverlay.visibility = View.GONE
        topBar.alpha = 1f
        bottomWrapper.alpha = 1f
        if (uri == null) {
            Toast.makeText(activity, str(R.string.video_export_failed), Toast.LENGTH_LONG).show()
            return
        }
        Toast.makeText(activity, str(R.string.video_saved), Toast.LENGTH_LONG).show()
        closeInternal(uri)
    }

    private fun cancelExport() {
        if (!exporting || cancelRequested) return
        val h = exportHandle
        if (h == 0L) return
        cancelRequested = true
        exportText.text = str(R.string.video_export_cancelled)
        runCatching { exportClient.cancel(h) }
    }

    private fun exportBaseName(): String {
        val base = item.name.substringBeforeLast('.').ifBlank { "video" }
            .replace(Regex("[^A-Za-z0-9._-]"), "_")
        return "${base}_edited"
    }

    /**
     * Copies [file] into `Movies/OpenCodecs` with a unique name; returns the
     * published MediaStore URI (or a file URI on API 26-28).  API 29+ writes
     * with `IS_PENDING=1` and clears it only after the full copy succeeds.
     */
    private fun saveExportToMediaStore(file: File, baseName: String): Uri? {
        val mime = "video/mp4"
        if (Build.VERSION.SDK_INT >= 29) {
            val resolver = activity.contentResolver
            val rel = "Movies/OpenCodecs"
            val existing = HashSet<String>()
            runCatching {
                resolver.query(
                    MediaStore.Video.Media.EXTERNAL_CONTENT_URI,
                    arrayOf(MediaStore.MediaColumns.DISPLAY_NAME),
                    "${MediaStore.MediaColumns.RELATIVE_PATH} LIKE ?",
                    arrayOf("$rel%"),
                    null,
                )?.use { cursor ->
                    while (cursor.moveToNext()) cursor.getString(0)?.let { existing.add(it) }
                }
            }
            var name = "$baseName.mp4"
            var n = 2
            while (name in existing) {
                name = "${baseName}_$n.mp4"
                n++
            }
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                put(MediaStore.MediaColumns.MIME_TYPE, mime)
                put(MediaStore.MediaColumns.RELATIVE_PATH, rel)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: return null
            return try {
                resolver.openOutputStream(uri)?.use { out ->
                    file.inputStream().use { ins -> ins.copyTo(out, 64 * 1024) }
                } ?: throw IOException("MediaStore output stream unavailable")
                val done = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
                resolver.update(uri, done, null, null)
                uri
            } catch (_: Throwable) {
                runCatching { resolver.delete(uri, null, null) }
                null
            }
        }
        @Suppress("DEPRECATION")
        val publicDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES)
        val dir = File(publicDir, "OpenCodecs").apply { mkdirs() }
        var dest = File(dir, "$baseName.mp4")
        var n = 2
        while (dest.exists()) {
            dest = File(dir, "${baseName}_$n.mp4")
            n++
        }
        file.inputStream().use { ins -> dest.outputStream().use { out -> ins.copyTo(out, 64 * 1024) } }
        MediaScannerConnection.scanFile(activity, arrayOf(dest.absolutePath), arrayOf(mime), null)
        return Uri.fromFile(dest)
    }

    // ------------------------------------------------------------------
    // Teardown

    private fun closeInternal(savedUri: Uri?, notify: Boolean = true) {
        if (closed) return
        closed = true
        mainHandler.removeCallbacks(exportPoll)
        renderPending?.let { mainHandler.removeCallbacks(it) }
        renderPending = null
        adjustSettle?.let { mainHandler.removeCallbacks(it) }
        adjustSettle = null
        exportOverlay.visibility = View.GONE
        // Stop any in-flight export before freeing its job.
        if (exportHandle != 0L) {
            runCatching { exportClient.cancel(exportHandle) }
            releaseExportHandle()
        }
        outFile?.let { runCatching { it.delete() } }
        outFile = null
        if (::rustVideo.isInitialized) runCatching { rustVideo.release() }
        if (::strip.isInitialized) runCatching { strip.releaseTiles() }
        clearFilterThumbnails()
        filterSource?.let { if (!it.isRecycled) it.recycle() }
        filterSource = null
        localPath?.let { path ->
            if (activity.cacheDir.absolutePath.let { path.startsWith(it) }) {
                runCatching { File(path).delete() }
            }
        }
        localPath = null
        thumbsExecutor.shutdownNow()
        workExecutor.shutdownNow()
        saveExecutor.shutdownNow()
        (overlay.parent as? ViewGroup)?.removeView(overlay)
        if (notify) runCatching { onClosed(savedUri) }
    }

    private companion object {
        const val PREVIEW_MAX_DIM = 1280
        const val THUMB_COUNT = 10
        const val THUMB_PX = 192
        const val FILTER_SRC_PX = 192
        const val CANCELLED = "__cancelled__"
    }
}
