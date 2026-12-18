package org.opencodecs.heicviewer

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
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.AdapterView
import android.widget.BaseAdapter
import android.widget.Button
import android.widget.FrameLayout
import android.widget.GridView
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import kotlin.math.max

/**
 * HEIC viewer: decodes iPhone `.heic`/`.heif` stills with the Rust
 * `oc-heif` decoder (via JNI) regardless of device MediaCodec support.
 *
 * Entry points: launcher, `ACTION_VIEW` ("Open with"), `ACTION_SEND`
 * and `ACTION_SEND_MULTIPLE` ("Share to"), and the in-app Storage
 * Access Framework picker (multi-select).  Opened images form a
 * queue navigable with prev/next, the thumbnail strip and the grid
 * picker, and can be auto-advanced by the slideshow mode.
 * Orientation is applied by the decoder (`irot`/`imir`/`clap`); this
 * activity deliberately does not apply EXIF rotation on top.
 *
 * The main decode is capped at 4096 px on the longest edge in Rust
 * (review M1) and `OutOfMemoryError` is mapped to a named error
 * state instead of crashing the executor thread.
 */
class MainActivity : Activity() {

    private val native = HeicNative()
    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    private lateinit var imageView: ZoomableImageView
    private lateinit var statusView: TextView
    private lateinit var progressView: ProgressBar
    private lateinit var dimensionsView: TextView
    private lateinit var shareButton: Button
    private lateinit var saveButton: Button
    private lateinit var wallpaperButton: Button
    private lateinit var infoButton: Button
    private lateinit var prevButton: Button
    private lateinit var nextButton: Button
    private lateinit var thumbsButton: Button
    private lateinit var gridButton: Button
    private lateinit var slideshowButton: Button
    private lateinit var zoomInButton: Button
    private lateinit var zoomOutButton: Button
    private lateinit var zoomResetButton: Button
    private lateinit var zoomOneButton: Button
    private lateinit var zoomSlider: SeekBar
    private lateinit var zoomLabel: TextView
    private lateinit var infoPanel: LinearLayout
    private lateinit var infoText: TextView
    private lateinit var stripScroll: HorizontalScrollView
    private lateinit var stripLayout: LinearLayout
    private lateinit var gridOverlay: FrameLayout
    private lateinit var gridView: GridView
    private lateinit var recentPanel: LinearLayout
    private lateinit var recentList: LinearLayout

    private val queue = mutableListOf<Uri>()
    private var currentIndex = -1
    private var currentBitmap: Bitmap? = null
    private var currentInfo: DecodedPhoto? = null

    /** Bitmaps an in-flight share/save/wallpaper still needs; never
     *  recycle these even if a newer load replaces them on screen
     *  (review m5 share/recycle race).  Only touched on the UI thread
     *  for add/remove; membership checks happen there too. */
    private val protectedBitmaps = mutableSetOf<Bitmap>()

    /** Thumbnail cache by Uri (capped 256 px decodes, plus the main photo). */
    private val thumbCache = mutableMapOf<Uri, Bitmap>()

    /** URIs with a thumbnail decode already queued (UI-thread only). */
    private val thumbInFlight = mutableSetOf<Uri>()

    @Volatile
    private var loadGeneration = 0
    private var updatingSlider = false

    // Slideshow -------------------------------------------------------
    private var slideshowOn = false
    private var slideshowIntervalMs = 3_000L
    private val slideshowIntervals = longArrayOf(3_000L, 5_000L, 10_000L)
    private var slideshowIntervalIndex = 0
    private val slideshowRunnable = object : Runnable {
        override fun run() {
            if (!slideshowOn) return
            if (queue.size > 1) loadIndex((currentIndex + 1) % queue.size, fromSlideshow = true)
            mainHandler.postDelayed(this, slideshowIntervalMs)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildUi()
        val restoredUris = savedInstanceState?.getStringArrayList(KEY_QUEUE)
        val restoredIndex = savedInstanceState?.getInt(KEY_INDEX, -1) ?: -1
        when {
            !restoredUris.isNullOrEmpty() -> {
                queue.clear()
                restoredUris.mapTo(queue) { Uri.parse(it) }
                loadIndex(restoredIndex.coerceIn(0, queue.lastIndex))
            }
            else -> handleIntent(intent)
        }
        // Review m5: only flash "No photo open" when nothing is
        // loading (loadGeneration still 0 and the queue is empty);
        // VIEW/SEND loads above already hid the status and started
        // the spinner, so this must not overwrite them.
        if (loadGeneration == 0 && queue.isEmpty()) {
            showStatus(getString(R.string.no_image_title) + "\n" + getString(R.string.no_image_body))
            refreshRecents()
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIntent(intent)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        if (queue.isNotEmpty()) {
            outState.putStringArrayList(KEY_QUEUE, ArrayList(queue.map { it.toString() }))
        }
        outState.putInt(KEY_INDEX, currentIndex)
    }

    override fun onDestroy() {
        stopSlideshow()
        executor.shutdownNow()
        super.onDestroy()
    }

    // ------------------------------------------------------------------
    // UI construction (programmatic views: no layout XML to keep in sync)

    private fun buildUi() {
        val root = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }

        imageView = ZoomableImageView(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
            contentDescription = getString(R.string.image_description)
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_YES
        }
        root.addView(imageView)
        imageView.onZoomChanged = { multiple, _ ->
            zoomLabel.text = getString(R.string.zoom_level, multiple)
            if (!updatingSlider) {
                updatingSlider = true
                zoomSlider.progress = ZoomableImageView.multipleToSlider(multiple)
                updatingSlider = false
            }
        }

        progressView = ProgressBar(this).apply {
            visibility = View.GONE
            contentDescription = getString(R.string.loading)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.CENTER,
            )
        }
        root.addView(progressView)

        statusView = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 16f
            gravity = Gravity.CENTER
            contentDescription = getString(R.string.status_description)
            setPadding(dp(24), dp(24), dp(24), dp(24))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.CENTER,
            )
        }
        root.addView(statusView)

        // Recent-files panel: visible on the start screen (no photo
        // open) and hidden as soon as any image loads.
        recentPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(0xCC111111.toInt())
            setPadding(dp(16), dp(12), dp(16), dp(12))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM,
            ).apply { bottomMargin = dp(124) }
        }
        val recentTitle = TextView(this).apply {
            text = getString(R.string.recent_files)
            setTextColor(Color.WHITE)
            textSize = 15f
            contentDescription = getString(R.string.recent_files)
        }
        recentList = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        recentPanel.addView(recentTitle)
        recentPanel.addView(recentList)
        recentPanel.visibility = View.GONE
        root.addView(recentPanel)

        // Info panel (toggled from the top bar).
        infoPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(0xE6111111.toInt())
            setPadding(dp(16), dp(10), dp(16), dp(10))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP,
            ).apply { topMargin = dp(64) }
            visibility = View.GONE
        }
        infoText = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 13f
            contentDescription = getString(R.string.info_description)
        }
        val infoClose = toolbarButton(getString(R.string.close)) { hideInfo() }
        infoPanel.addView(infoText)
        infoPanel.addView(infoClose)
        root.addView(infoPanel)

        // Thumbnail strip (toggled; sits above the bottom bar area
        // via Gravity.CENTER_VERTICAL_END-equivalent: bottom offset
        // is handled by placing it at Gravity.BOTTOM with the bottom
        // panel added after it, so it draws above).
        stripLayout = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        stripScroll = HorizontalScrollView(this).apply {
            setBackgroundColor(0xAA000000.toInt())
            contentDescription = getString(R.string.thumbnail_strip)
            addView(stripLayout)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(84),
                Gravity.BOTTOM,
            ).apply { bottomMargin = dp(118) }
            visibility = View.GONE
        }
        root.addView(stripScroll)

        // Grid picker overlay.
        gridView = GridView(this).apply {
            numColumns = 3
            setBackgroundColor(0xF2111111.toInt())
            contentDescription = getString(R.string.grid_picker)
            adapter = ThumbGridAdapter()
            onItemClickListener = AdapterView.OnItemClickListener { _, _, position, _ ->
                hideGrid()
                loadIndex(position)
            }
        }
        gridOverlay = FrameLayout(this).apply {
            setBackgroundColor(Color.TRANSPARENT)
            addView(gridView)
            val closeButton = toolbarButton(getString(R.string.close)) { hideGrid() }.apply {
                layoutParams = FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    Gravity.TOP or Gravity.END,
                )
            }
            addView(closeButton)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
            visibility = View.GONE
        }
        // gridOverlay is added to the root last (below) so it draws
        // above the bars.

        // Top bar (scrollable so every control stays reachable on
        // narrow screens).
        val topBar = toolbar(Gravity.TOP)
        val openButton = toolbarButton(getString(R.string.open_image)) { openPicker() }
        prevButton = toolbarButton(getString(R.string.prev_image)) { stepQueue(-1) }
        nextButton = toolbarButton(getString(R.string.next_image)) { stepQueue(1) }
        shareButton = toolbarButton(getString(R.string.share)) { showShareDialog() }
        infoButton = toolbarButton(getString(R.string.info)) { toggleInfo() }
        topBar.addView(openButton)
        topBar.addView(prevButton)
        topBar.addView(nextButton)
        topBar.addView(shareButton)
        topBar.addView(infoButton)
        dimensionsView = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 13f
            gravity = Gravity.CENTER_VERTICAL
            contentDescription = getString(R.string.dimensions_description)
        }
        topBar.addView(dimensionsView)
        val topScroll = HorizontalScrollView(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP,
            )
            addView(topBar)
        }
        root.addView(topScroll)

        // Bottom panel: zoom row + action row.
        val bottomPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(0xAA000000.toInt())
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM,
            )
        }
        val zoomRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), dp(4), dp(8), dp(4))
        }
        zoomOutButton = toolbarButton("−", getString(R.string.zoom_out)) { imageView.zoomBy(1f / 1.5f) }
        zoomInButton = toolbarButton("+", getString(R.string.zoom_in)) { imageView.zoomBy(1.5f) }
        zoomResetButton = toolbarButton(getString(R.string.zoom_reset)) { imageView.resetZoom() }
        zoomOneButton = toolbarButton(getString(R.string.zoom_one_to_one)) {
            imageView.zoomToAbsolute(1f, imageView.width / 2f, imageView.height / 2f)
        }
        zoomSlider = SeekBar(this).apply {
            max = 1000
            progress = 0
            contentDescription = getString(R.string.zoom_slider)
            layoutParams = LinearLayout.LayoutParams(0, dp(48), 1f)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                    if (!fromUser || updatingSlider) return
                    imageView.setZoomMultiple(ZoomableImageView.sliderToMultiple(progress))
                }
                override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit
                override fun onStopTrackingTouch(seekBar: SeekBar?) = Unit
            })
        }
        zoomLabel = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 13f
            minWidth = dp(52)
            gravity = Gravity.CENTER
            contentDescription = getString(R.string.zoom_level_description)
            text = getString(R.string.zoom_level, 1f)
        }
        zoomRow.addView(zoomOutButton)
        zoomRow.addView(zoomSlider)
        zoomRow.addView(zoomInButton)
        zoomRow.addView(zoomLabel)
        bottomPanel.addView(zoomRow)

        val actionRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        saveButton = toolbarButton(getString(R.string.save_copy)) { saveCopy() }
        wallpaperButton = toolbarButton(getString(R.string.set_wallpaper)) { setWallpaper() }
        slideshowButton = toolbarButton(getString(R.string.slideshow_off)) { toggleSlideshow() }
        thumbsButton = toolbarButton(getString(R.string.thumbnails)) { toggleStrip() }
        gridButton = toolbarButton(getString(R.string.grid_picker)) { toggleGrid() }
        actionRow.addView(zoomResetButton)
        actionRow.addView(zoomOneButton)
        actionRow.addView(saveButton)
        actionRow.addView(wallpaperButton)
        actionRow.addView(slideshowButton)
        actionRow.addView(thumbsButton)
        actionRow.addView(gridButton)
        val actionScroll = HorizontalScrollView(this).apply { addView(actionRow) }
        bottomPanel.addView(actionScroll)
        root.addView(bottomPanel)
        root.addView(gridOverlay)

        setContentView(root)
        updateControlsEnabled()
    }

    private fun toolbar(gravity: Int): LinearLayout {
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(0xAA000000.toInt())
            setPadding(dp(8), dp(8), dp(8), dp(8))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                gravity,
            )
        }
        return bar
    }

    private fun toolbarButton(text: String, onClick: () -> Unit = {}): Button =
        toolbarButton(text, text, onClick)

    private fun toolbarButton(text: String, description: String, onClick: () -> Unit = {}): Button {
        return Button(this).apply {
            this.text = text
            contentDescription = description
            setTextColor(Color.WHITE)
            textSize = 14f
            minimumHeight = dp(48)
            setBackgroundColor(Color.TRANSPARENT)
            setOnClickListener { onClick() }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(8) }
        }
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    // ------------------------------------------------------------------
    // Opening images / queue

    private fun handleIntent(intent: Intent?) {
        if (intent == null) return
        val uris: List<Uri> = when (intent.action) {
            Intent.ACTION_VIEW -> listOfNotNull(intent.data)
            Intent.ACTION_SEND -> listOfNotNull(streamUri(intent))
            Intent.ACTION_SEND_MULTIPLE -> streamUris(intent)
            else -> emptyList()
        }
        if (uris.isNotEmpty()) loadQueue(uris, 0)
    }

    private fun streamUri(intent: Intent): Uri? {
        return if (Build.VERSION.SDK_INT >= 33) {
            intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra(Intent.EXTRA_STREAM) as? Uri
        }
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

    private fun openPicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
            putExtra(
                Intent.EXTRA_MIME_TYPES,
                arrayOf("image/heic", "image/heif", "image/heif-sequence", "image/avif", "image/*"),
            )
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            addFlags(Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION)
        }
        @Suppress("DEPRECATION")
        startActivityForResult(intent, REQUEST_OPEN_DOCUMENT)
    }

    @Deprecated("Framework picker result; kept to avoid an AndroidX dependency")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQUEST_OPEN_DOCUMENT || resultCode != RESULT_OK || data == null) return
        val uris = mutableListOf<Uri>()
        val clip = data.clipData
        if (clip != null) {
            for (i in 0 until clip.itemCount) {
                clip.getItemAt(i).uri?.let { uris.add(it) }
            }
        }
        if (uris.isEmpty()) data.data?.let { uris.add(it) }
        if (uris.isEmpty()) return
        for (uri in uris) {
            try {
                contentResolver.takePersistableUriPermission(
                    uri, Intent.FLAG_GRANT_READ_URI_PERMISSION,
                )
            } catch (_: SecurityException) {
                // Sender did not offer a persistable grant; the image
                // still displays for this session.
            }
        }
        loadQueue(uris, 0)
    }

    /** Replace the queue, remember the URIs as recents, load [startIndex]. */
    private fun loadQueue(uris: List<Uri>, startIndex: Int) {
        queue.clear()
        queue.addAll(uris)
        for (uri in uris) addRecent(uri)
        loadIndex(startIndex.coerceIn(0, (queue.lastIndex).coerceAtLeast(0)))
    }

    private fun loadIndex(index: Int, fromSlideshow: Boolean = false) {
        if (index !in queue.indices) return
        currentIndex = index
        val uri = queue[index]
        load(uri)
        if (stripScroll.visibility == View.VISIBLE || gridOverlay.visibility == View.VISIBLE) {
            refreshStrip()
            ensureThumbnails()
        }
    }

    private fun stepQueue(delta: Int) {
        if (queue.isEmpty()) return
        val next = (currentIndex + delta).let { ((it % queue.size) + queue.size) % queue.size }
        loadIndex(next)
    }

    // ------------------------------------------------------------------
    // Decoding

    private fun load(uri: Uri) {
        val generation = ++loadGeneration
        statusView.visibility = View.GONE
        recentPanel.visibility = View.GONE
        progressView.visibility = View.VISIBLE
        dimensionsView.text = ""
        executor.execute {
            var photo: DecodedPhoto? = null
            var errorText: String? = null
            try {
                if (!HeicNative.libraryLoaded) {
                    errorText = getString(R.string.native_missing)
                } else {
                    val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() }
                        ?: throw HeicDecodeException("invalid", "Could not open the image Uri")
                    photo = native.decodeDetailed(bytes, HeicNative.DEFAULT_MAX_DIM)
                }
            } catch (e: HeicDecodeException) {
                errorText = errorMessageFor(e)
            } catch (e: UnsatisfiedLinkError) {
                errorText = getString(R.string.native_missing)
            } catch (e: OutOfMemoryError) {
                // Review M1: an Error, not an Exception — name it
                // instead of crashing the executor thread.
                errorText = getString(R.string.out_of_memory)
            } catch (e: Exception) {
                errorText = getString(R.string.invalid_file) + "\n" + (e.message ?: e.javaClass.simpleName)
            }
            val resultPhoto = photo
            val resultError = errorText
            runOnUiThread {
                if (generation != loadGeneration) {
                    // Review m5: a stale generation's bitmap must be
                    // recycled (it was never displayed).
                    resultPhoto?.bitmap?.recycle()
                    return@runOnUiThread
                }
                progressView.visibility = View.GONE
                if (resultPhoto != null) {
                    val bitmap = resultPhoto.bitmap
                    val old = currentBitmap
                    currentBitmap = bitmap
                    currentInfo = resultPhoto
                    if (!thumbCache.containsKey(uri)) {
                        thumbCache[uri] = thumbCopyOf(bitmap)
                    }
                    imageView.setPhoto(bitmap)
                    statusView.visibility = View.GONE
                    dimensionsView.text = dimensionsText(resultPhoto)
                    imageView.contentDescription =
                        getString(R.string.image_description_dims, resultPhoto.bitmap.width, resultPhoto.bitmap.height)
                    // Recycle the replaced bitmap only if no
                    // in-flight share/save/wallpaper still needs it.
                    if (old != null && old !== bitmap && old !in protectedBitmaps) old.recycle()
                    if (infoPanel.visibility == View.VISIBLE) updateInfoPanel()
                    refreshStrip()
                } else {
                    showStatus(resultError ?: getString(R.string.decode_failed))
                    if (queue.isEmpty()) refreshRecents()
                }
                updateControlsEnabled()
            }
        }
    }

    private fun dimensionsText(photo: DecodedPhoto): String {
        val shown = "${photo.originalWidth} × ${photo.originalHeight}"
        return if (photo.downscaled) {
            getString(R.string.dimensions_downscaled, shown, photo.bitmap.width, photo.bitmap.height)
        } else {
            getString(R.string.dimensions, photo.originalWidth, photo.originalHeight)
        }
    }

    private fun errorMessageFor(e: HeicDecodeException): String {
        val heading = when (e.kind) {
            "brotli" -> getString(R.string.unsupported_brotli)
            "uncC-block" -> getString(R.string.unsupported_uncC_block)
            "mini-hdr" -> getString(R.string.unsupported_mini_hdr)
            "msf1-sequence" -> getString(R.string.unsupported_msf1_sequence)
            "icc" -> getString(R.string.unsupported_icc)
            "unsupported-feature" -> getString(R.string.unsupported_feature)
            else -> getString(R.string.invalid_file)
        }
        val detail = e.message?.takeIf { it.isNotBlank() }
        return if (detail != null) "$heading\n$detail" else heading
    }

    // ------------------------------------------------------------------
    // Info panel

    private fun toggleInfo() {
        if (infoPanel.visibility == View.VISIBLE) hideInfo() else {
            updateInfoPanel()
            infoPanel.visibility = View.VISIBLE
        }
    }

    private fun hideInfo() {
        infoPanel.visibility = View.GONE
    }

    private fun updateInfoPanel() {
        val info = currentInfo
        val uri = queue.getOrNull(currentIndex)
        val lines = mutableListOf<String>()
        if (uri != null) {
            lines.add(getString(R.string.info_name, displayName(uri)))
            querySize(uri)?.let { lines.add(getString(R.string.info_size, formatBytes(it))) }
            lines.add(getString(R.string.info_uri, uri.toString()))
        }
        if (info != null) {
            lines.add(getString(R.string.info_shown, info.bitmap.width, info.bitmap.height))
            lines.add(getString(R.string.info_original, info.originalWidth, info.originalHeight))
            lines.add(getString(R.string.info_alpha, if (info.hasAlpha) getString(R.string.yes) else getString(R.string.no)))
            lines.add(
                getString(
                    R.string.info_downscaled,
                    if (info.downscaled) getString(R.string.yes) else getString(R.string.no),
                ),
            )
        }
        if (queue.isNotEmpty()) {
            lines.add(getString(R.string.info_queue, currentIndex + 1, queue.size))
        }
        lines.add(getString(R.string.info_format))
        lines.add(getString(R.string.info_orientation))
        if (HeicNative.libraryLoaded) {
            lines.add(getString(R.string.info_native, runCatching { native.version() }.getOrDefault("?")))
        }
        infoText.text = lines.joinToString("\n")
    }

    private fun displayName(uri: Uri): String {
        if (uri.scheme == "content") {
            runCatching {
                contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                    if (c.moveToFirst()) {
                        val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                        if (idx >= 0) return c.getString(idx) ?: uri.lastPathSegment ?: uri.toString()
                    }
                }
            }
        }
        return uri.lastPathSegment ?: uri.toString()
    }

    private fun querySize(uri: Uri): Long? {
        return try {
            when (uri.scheme) {
                "content" -> contentResolver.query(
                    uri, arrayOf(OpenableColumns.SIZE), null, null, null,
                )?.use { c ->
                    if (c.moveToFirst() && !c.isNull(0)) c.getLong(0) else null
                }
                "file" -> uri.path?.let { File(it).length().takeIf { len -> len > 0 } }
                else -> null
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun formatBytes(size: Long): String {
        return when {
            size < 1024 -> getString(R.string.bytes_unit, size)
            size < 1024 * 1024 -> getString(R.string.kib_unit, size.toDouble() / 1024.0)
            else -> getString(R.string.mib_unit, size.toDouble() / (1024.0 * 1024.0))
        }
    }

    // ------------------------------------------------------------------
    // Thumbnail strip + grid picker

    private fun toggleStrip() {
        if (stripScroll.visibility == View.VISIBLE) {
            stripScroll.visibility = View.GONE
        } else {
            stripScroll.visibility = View.VISIBLE
            refreshStrip()
            ensureThumbnails()
        }
    }

    private fun toggleGrid() {
        if (gridOverlay.visibility == View.VISIBLE) hideGrid() else {
            gridOverlay.visibility = View.VISIBLE
            (gridView.adapter as? ThumbGridAdapter)?.notifyDataSetChanged()
            ensureThumbnails()
        }
    }

    private fun hideGrid() {
        gridOverlay.visibility = View.GONE
    }

    private fun refreshStrip() {
        stripLayout.removeAllViews()
        queue.forEachIndexed { index, uri ->
            val isCurrent = index == currentIndex
            val view = ImageView(this).apply {
                layoutParams = LinearLayout.LayoutParams(dp(64), dp(64)).apply {
                    marginEnd = dp(6)
                    gravity = Gravity.CENTER_VERTICAL
                }
                scaleType = ImageView.ScaleType.CENTER_CROP
                contentDescription = getString(R.string.open_image_named, displayName(uri))
                setBackgroundColor(if (isCurrent) Color.rgb(0x3C, 0x6E, 0xB8) else Color.DKGRAY)
                tag = uri
                setOnClickListener { loadIndex(index) }
            }
            thumbCache[uri]?.let { view.setImageBitmap(it) }
            stripLayout.addView(view)
        }
    }

    private fun ensureThumbnails() {
        for (uri in queue) {
            if (thumbCache.containsKey(uri) || !thumbInFlight.add(uri)) continue
            val generation = loadGeneration
            executor.execute {
                val bmp: Bitmap? = try {
                    if (!HeicNative.libraryLoaded) null else {
                        val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: null
                        bytes?.let { native.decodeDetailed(it, HeicNative.THUMB_MAX_DIM).bitmap }
                    }
                } catch (_: Exception) {
                    null
                } catch (_: OutOfMemoryError) {
                    null
                }
                runOnUiThread {
                    thumbInFlight.remove(uri)
                    if (bmp != null) {
                        // Keep the cache bounded to the queue; a
                        // stale thumbnail for a replaced queue entry
                        // is still harmless (keyed by Uri).
                        thumbCache[uri] = bmp
                        if (generation == loadGeneration) refreshStrip()
                        (gridView.adapter as? ThumbGridAdapter)?.notifyDataSetChanged()
                    }
                }
            }
        }
    }

    private inner class ThumbGridAdapter : BaseAdapter() {
        override fun getCount(): Int = queue.size
        override fun getItem(position: Int): Uri = queue[position]
        override fun getItemId(position: Int): Long = position.toLong()
        override fun getView(position: Int, convertView: View?, parent: ViewGroup?): View {
            val uri = queue[position]
            val view = (convertView as? ImageView) ?: ImageView(this@MainActivity).apply {
                layoutParams = ViewGroup.LayoutParams(dp(110), dp(110))
                scaleType = ImageView.ScaleType.CENTER_CROP
            }
            view.contentDescription = getString(R.string.open_image_named, displayName(uri))
            view.setBackgroundColor(if (position == currentIndex) Color.rgb(0x3C, 0x6E, 0xB8) else Color.DKGRAY)
            val bmp = thumbCache[uri]
            if (bmp != null) view.setImageBitmap(bmp) else view.setImageBitmap(null)
            return view
        }
    }

    // ------------------------------------------------------------------
    // Recents (persisted URIs; SAF grants taken persistable in the picker)

    private fun addRecent(uri: Uri) {
        val prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val stored = prefs.getString(KEY_RECENTS, null)
        val list = mutableListOf<String>()
        if (!stored.isNullOrEmpty()) list.addAll(stored.split("\n").filter { it.isNotBlank() })
        val value = uri.toString()
        list.remove(value)
        list.add(0, value)
        prefs.edit().putString(KEY_RECENTS, list.take(12).joinToString("\n")).apply()
    }

    private fun refreshRecents() {
        recentList.removeAllViews()
        val prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val stored = prefs.getString(KEY_RECENTS, null) ?: ""
        val uris = stored.split("\n").filter { it.isNotBlank() }.mapNotNull { runCatching { Uri.parse(it) }.getOrNull() }
        var shown = 0
        for (uri in uris) {
            if (shown >= 6) break
            val button = Button(this).apply {
                text = displayName(uri)
                contentDescription = getString(R.string.open_recent, text)
                setTextColor(Color.WHITE)
                textSize = 14f
                minimumHeight = dp(48)
                setBackgroundColor(Color.TRANSPARENT)
                gravity = Gravity.START or Gravity.CENTER_VERTICAL
                setOnClickListener { loadQueue(listOf(uri), 0) }
            }
            recentList.addView(button)
            shown++
        }
        recentPanel.visibility = if (shown > 0 && queue.isEmpty() && currentBitmap == null) View.VISIBLE else View.GONE
    }

    // ------------------------------------------------------------------
    // Share / save / wallpaper — all capture the bitmap and protect
    // it from recycling while the background work is in flight.

    private fun showShareDialog() {
        val bitmap = currentBitmap ?: return
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(8))
        }
        val qualityLabel = TextView(this).apply {
            text = getString(R.string.jpeg_quality, 85)
            contentDescription = getString(R.string.jpeg_quality_description)
        }
        val qualityBar = SeekBar(this).apply {
            min = 10
            max = 100
            progress = 85
            contentDescription = getString(R.string.jpeg_quality_description)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                    qualityLabel.text = getString(R.string.jpeg_quality, progress)
                }
                override fun onStartTrackingTouch(sb: SeekBar?) = Unit
                override fun onStopTrackingTouch(sb: SeekBar?) = Unit
            })
        }
        val pngButton = Button(this).apply {
            text = getString(R.string.share_png)
            contentDescription = getString(R.string.share_png)
            minimumHeight = dp(48)
        }
        val jpegButton = Button(this).apply {
            text = getString(R.string.share_jpeg)
            contentDescription = getString(R.string.share_jpeg)
            minimumHeight = dp(48)
        }
        container.addView(pngButton)
        container.addView(qualityLabel)
        container.addView(qualityBar)
        container.addView(jpegButton)
        val dialog = AlertDialog.Builder(this)
            .setTitle(getString(R.string.share))
            .setView(container)
            .setNegativeButton(getString(R.string.close), null)
            .create()
        pngButton.setOnClickListener {
            dialog.dismiss()
            shareAs(bitmap, Bitmap.CompressFormat.PNG, 100, "png", "image/png")
        }
        jpegButton.setOnClickListener {
            dialog.dismiss()
            shareAs(bitmap, Bitmap.CompressFormat.JPEG, qualityBar.progress, "jpg", "image/jpeg")
        }
        dialog.show()
    }

    private fun shareAs(
        bitmap: Bitmap,
        format: Bitmap.CompressFormat,
        quality: Int,
        extension: String,
        mime: String,
    ) {
        protectedBitmaps.add(bitmap)
        executor.execute {
            var uri: Uri? = null
            try {
                val dir = ShareCacheProvider.sharedDir(this)
                val file = File(dir, "shared.$extension")
                FileOutputStream(file).use { out ->
                    check(bitmap.compress(format, quality, out))
                }
                uri = ShareCacheProvider.uriFor(this, file)
            } catch (_: Exception) {
                uri = null
            } catch (_: OutOfMemoryError) {
                uri = null
            }
            val shareUri = uri
            runOnUiThread {
                releaseProtected(bitmap)
                if (shareUri == null) {
                    Toast.makeText(this, getString(R.string.share_failed), Toast.LENGTH_SHORT).show()
                    return@runOnUiThread
                }
                val intent = Intent(Intent.ACTION_SEND).apply {
                    type = mime
                    putExtra(Intent.EXTRA_STREAM, shareUri)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                startActivity(Intent.createChooser(intent, getString(R.string.share)))
            }
        }
    }

    private fun saveCopy() {
        val bitmap = currentBitmap ?: return
        if (Build.VERSION.SDK_INT < 29 &&
            checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED
        ) {
            // Legacy external-storage path (API 26-28): needs the
            // runtime permission; the user taps Save again after
            // granting. API 29+ uses MediaStore with no permission.
            requestPermissions(arrayOf(Manifest.permission.WRITE_EXTERNAL_STORAGE), REQUEST_WRITE_STORAGE)
            Toast.makeText(this, getString(R.string.save_permission_needed), Toast.LENGTH_LONG).show()
            return
        }
        protectedBitmaps.add(bitmap)
        val uri = queue.getOrNull(currentIndex)
        val baseName = (uri?.let { displayName(it) } ?: "heic-image")
            .substringBeforeLast('.').ifBlank { "heic-image" }
            .replace(Regex("[^A-Za-z0-9._-]"), "_")
        executor.execute {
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

    private fun saveViaMediaStore(bitmap: Bitmap, fileName: String): String {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/OpenCodecs")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val collection = MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        val uri = contentResolver.insert(collection, values)
            ?: throw IllegalStateException("MediaStore insert failed")
        try {
            contentResolver.openOutputStream(uri)?.use { out ->
                check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, out))
            } ?: throw IllegalStateException("MediaStore output stream unavailable")
        } finally {
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            runCatching { contentResolver.update(uri, values, null, null) }
        }
        return fileName
    }

    private fun saveLegacy(bitmap: Bitmap, fileName: String): String {
        @Suppress("DEPRECATION")
        val dir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), "OpenCodecs")
        dir.mkdirs()
        val file = File(dir, fileName)
        FileOutputStream(file).use { out ->
            check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, out))
        }
        android.media.MediaScannerConnection.scanFile(this, arrayOf(file.absolutePath), arrayOf("image/png"), null)
        return fileName
    }

    private fun setWallpaper() {
        val bitmap = currentBitmap ?: return
        protectedBitmaps.add(bitmap)
        executor.execute {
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

    /** Remove [bitmap] from the protected set; recycle it if a newer
     *  photo has replaced it on screen in the meantime. */
    private fun releaseProtected(bitmap: Bitmap) {
        protectedBitmaps.remove(bitmap)
        if (bitmap !== currentBitmap) bitmap.recycle()
    }

    // ------------------------------------------------------------------
    // Slideshow

    private fun toggleSlideshow() {
        if (slideshowOn) {
            stopSlideshow()
        } else {
            slideshowOn = true
            slideshowIntervalMs = slideshowIntervals[slideshowIntervalIndex]
            slideshowIntervalIndex = (slideshowIntervalIndex + 1) % slideshowIntervals.size
            slideshowButton.text = getString(R.string.slideshow_on, slideshowIntervalMs / 1000)
            slideshowButton.contentDescription = getString(R.string.slideshow_stop)
            mainHandler.removeCallbacks(slideshowRunnable)
            mainHandler.postDelayed(slideshowRunnable, slideshowIntervalMs)
            Toast.makeText(
                this,
                getString(R.string.slideshow_on, slideshowIntervalMs / 1000),
                Toast.LENGTH_SHORT,
            ).show()
        }
        updateControlsEnabled()
    }

    private fun stopSlideshow() {
        slideshowOn = false
        mainHandler.removeCallbacks(slideshowRunnable)
        if (::slideshowButton.isInitialized) {
            slideshowButton.text = getString(R.string.slideshow_off)
            slideshowButton.contentDescription = getString(R.string.slideshow_start)
        }
    }

    // ------------------------------------------------------------------

    private fun showStatus(text: String) {
        statusView.text = text
        statusView.visibility = View.VISIBLE
    }

    private fun updateControlsEnabled() {
        val hasPhoto = currentBitmap != null
        val multi = queue.size > 1
        shareButton.isEnabled = hasPhoto
        saveButton.isEnabled = hasPhoto
        wallpaperButton.isEnabled = hasPhoto
        infoButton.isEnabled = hasPhoto
        zoomInButton.isEnabled = hasPhoto
        zoomOutButton.isEnabled = hasPhoto
        zoomResetButton.isEnabled = hasPhoto
        zoomOneButton.isEnabled = hasPhoto
        zoomSlider.isEnabled = hasPhoto
        prevButton.isEnabled = multi
        nextButton.isEnabled = multi
        thumbsButton.isEnabled = queue.isNotEmpty()
        gridButton.isEnabled = queue.isNotEmpty()
        slideshowButton.isEnabled = multi
        if (!multi) stopSlideshowQuietly()
    }

    private fun stopSlideshowQuietly() {
        if (slideshowOn) {
            slideshowOn = false
            mainHandler.removeCallbacks(slideshowRunnable)
            slideshowButton.text = getString(R.string.slideshow_off)
            slideshowButton.contentDescription = getString(R.string.slideshow_start)
        }
    }

    /** A thumbnail copy that is never the source bitmap itself, so
     *  the cache can never hand out a bitmap the loader recycles.
     *  Aspect ratio is preserved; the longest edge is capped. */
    private fun thumbCopyOf(source: Bitmap): Bitmap {
        val longest = max(source.width, source.height)
        val copy = if (longest <= HeicNative.THUMB_MAX_DIM) {
            Bitmap.createBitmap(source)
        } else {
            val scale = HeicNative.THUMB_MAX_DIM.toFloat() / longest.toFloat()
            val w = (source.width * scale).toInt().coerceAtLeast(1)
            val h = (source.height * scale).toInt().coerceAtLeast(1)
            Bitmap.createScaledBitmap(source, w, h, true)
        }
        return if (copy === source) Bitmap.createBitmap(source) else copy
    }

    private companion object {
        const val REQUEST_OPEN_DOCUMENT = 1001
        const val REQUEST_WRITE_STORAGE = 1002
        const val KEY_QUEUE = "org.opencodecs.heicviewer.queue"
        const val KEY_INDEX = "org.opencodecs.heicviewer.index"
        const val PREFS = "oc-heic-viewer"
        const val KEY_RECENTS = "recents"
    }
}
