package org.opencodecs.ocphotos

import android.app.Activity
import android.app.Dialog
import android.app.WallpaperManager
import android.content.ClipData
import android.content.ComponentName
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.concurrent.Executors

/**
 * iPhone-Photos-style dark share sheet for photos, videos and mixed
 * selections.
 *
 * Layout (top to bottom): a fixed glass header with the primary
 * thumbnail, "N Photos/Videos Selected" title, duration + "Location
 * Included" subtitle and a close button; a scrollable body with an
 * expandable Options block (JPEG / PNG / Original and JPEG quality,
 * videos share without re-encoding), horizontally scrolling preview
 * cards with check badges and video durations, an Apps row of the
 * device's real share targets (queried from [PackageManager]) plus a
 * More tile, and the bottom action rows (Add to Album, Share with
 * Another App, Set as Wallpaper for a single photo).
 *
 * Sharing prepares files on one background thread into
 * `cache/shared/share-<ts>-<i>.<ext>`: the current photo (when the
 * viewer supplied its decoded [currentBitmap]) is re-encoded with the
 * pure-Rust `oc-image` PNG/JPEG codecs, every other photo and every
 * video is copied byte-for-byte without re-encoding.  The files are
 * exposed through [ShareCacheProvider] with a per-URI read grant and
 * sent with [Intent.ACTION_SEND] / [Intent.ACTION_SEND_MULTIPLE],
 * `ClipData` and the matching image, video or generic wildcard MIME type.
 */
class ShareSheet(
    private val activity: Activity,
    items: List<PhotoItem>,
    selectedKeys: Set<String>,
    private val thumbLoader: ThumbLoader,
    private val currentBitmap: Bitmap? = null,
    private val currentItem: PhotoItem? = null,
    private val onClosed: (() -> Unit)? = null,
) {
    private enum class PhotoFormat { JPEG, PNG, ORIGINAL }

    private data class ShareTarget(
        val pkg: String,
        val cls: String,
        val label: String,
        val icon: Drawable?,
    )

    private val allItems: List<PhotoItem> = items.distinctBy { keyOf(it) }
    private val selected = LinkedHashSet<String>().apply {
        allItems.mapNotNullTo(this) { item -> keyOf(item).takeIf { it in selectedKeys } }
        if (isEmpty()) allItems.firstOrNull()?.let { add(keyOf(it)) }
    }

    /** From the library files go out as they are, unless another format is chosen. */
    private var format = if (currentBitmap != null) PhotoFormat.JPEG else PhotoFormat.ORIGINAL
    private var quality = 85
    private var optionsOpen = false
    private var preparing = false
    @Volatile private var closed = false

    private val executor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "share-sheet").apply { isDaemon = true }
    }
    private val dialog = Dialog(activity, android.R.style.Theme_DeviceDefault_Dialog_NoActionBar)
    private val targetCache = HashMap<String, List<ShareTarget>>()
    private val resolvedDurations = HashMap<String, Long>()
    private val durationPending = HashSet<String>()
    private val durationLock = Any()

    private lateinit var sheet: LinearLayout
    private lateinit var headerThumb: ImageView
    private lateinit var headerTitle: TextView
    private lateinit var headerSubtitle: TextView
    private lateinit var optionsChevron: GlyphView
    private lateinit var optionsBody: LinearLayout
    private lateinit var formatRow: LinearLayout
    private lateinit var qualityRow: LinearLayout
    private lateinit var qualityLabel: TextView
    private lateinit var qualityBar: SeekBar
    private lateinit var videoNote: TextView
    private lateinit var previewRow: LinearLayout
    private lateinit var appsRow: LinearLayout
    private lateinit var addAlbumRow: LinearLayout
    private lateinit var shareWithRow: LinearLayout
    private lateinit var wallpaperRow: LinearLayout
    private lateinit var preparingOverlay: FrameLayout

    private val cards = ArrayList<PreviewCard>()
    private val formatChips = ArrayList<Pair<PhotoFormat, TextView>>()
    private val sheetRoot: FrameLayout = FrameLayout(activity)

    init {
        buildViews()
    }

    // ------------------------------------------------------------------
    // Public entry points

    /** Shows the sheet.  [onClosed] runs after it is dismissed. */
    fun show() {
        dialog.setOnDismissListener {
            closed = true
            executor.shutdown()
            runCatching { onClosed?.invoke() }
        }
        dialog.setContentView(sheetRoot)
        dialog.show()
        val dm = activity.resources.displayMetrics
        val sheetHeight = (dm.heightPixels * 0.93f).toInt()
        dialog.window?.apply {
            setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
            setLayout(ViewGroup.LayoutParams.MATCH_PARENT, sheetHeight)
            setGravity(Gravity.BOTTOM)
            addFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND)
            setDimAmount(0.55f)
        }
        updateAll()
        ensureDurations()
        sheet.translationY = dp(28).toFloat()
        sheet.alpha = 0f
        sheet.animate()
            .translationY(0f)
            .alpha(1f)
            .setDuration(260)
            .setInterpolator(Ui.spring())
            .start()
    }

    // ------------------------------------------------------------------
    // Layout

    private fun dp(value: Int): Int = Ui.dp(activity, value)

    private fun str(id: Int, vararg args: Any): String = activity.getString(id, *args)

    private fun label(sizeSp: Float, color: Int, bold: Boolean = false): TextView =
        TextView(activity).apply {
            textSize = sizeSp
            setTextColor(color)
            includeFontPadding = false
            if (bold) setTypeface(typeface, Typeface.BOLD)
        }

    private fun selectableBackground(): Drawable? {
        val value = TypedValue()
        return if (activity.theme.resolveAttribute(android.R.attr.selectableItemBackground, value, true)) {
            activity.getDrawable(value.resourceId)
        } else {
            null
        }
    }

    private fun buildViews() {
        val radius = dp(18).toFloat()
        sheet = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadii = floatArrayOf(radius, radius, radius, radius, 0f, 0f, 0f, 0f)
                setColor(0xFF1C1C1E.toInt())
                setStroke(dp(1).coerceAtLeast(1), 0x33FFFFFF)
            }
            clipToOutline = true
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            ).apply { topMargin = dp(8) }
        }

        // Header: thumbnail + count title + subtitle + close circle.
        val header = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(12), dp(14), dp(10))
        }
        headerThumb = ImageView(activity).apply {
            layoutParams = LinearLayout.LayoutParams(dp(44), dp(44))
            scaleType = ImageView.ScaleType.CENTER_CROP
            setBackgroundColor(Ui.cellPlaceholder(activity))
            roundClip(8f)
        }
        header.addView(headerThumb)
        val headerTexts = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = dp(12)
                marginEnd = dp(8)
            }
        }
        headerTitle = label(17f, Color.WHITE, bold = true).apply {
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        headerSubtitle = label(12f, 0xB3FFFFFF.toInt()).apply {
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(3) }
        }
        headerTexts.addView(headerTitle)
        headerTexts.addView(headerSubtitle)
        header.addView(headerTexts)
        val close = FrameLayout(activity).apply {
            // Larger to touch than it looks.
            layoutParams = LinearLayout.LayoutParams(dp(48), dp(48)).apply { marginEnd = -dp(9) }
            background = android.graphics.drawable.InsetDrawable(
                GradientDrawable().apply {
                    shape = GradientDrawable.OVAL
                    setColor(0x33FFFFFF)
                },
                dp(9),
            )
            contentDescription = str(R.string.close)
            setOnClickListener { if (!preparing) dismissSheet() }
            addView(GlyphView(activity, Glyphs.CLOSE).apply {
                color = Color.WHITE
                layoutParams = FrameLayout.LayoutParams(dp(14), dp(14), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
        }
        header.addView(close)
        sheet.addView(header)

        // Scrollable body.
        val scroll = ScrollView(activity).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f,
            )
            isFillViewport = false
            overScrollMode = View.OVER_SCROLL_NEVER
            isVerticalScrollBarEnabled = false
        }
        val content = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, 0, 0, dp(10))
        }

        // Options row (expandable).
        val optionsToggle = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(10), dp(16), dp(10))
            isClickable = true
            background = selectableBackground()
            contentDescription = str(R.string.share_options)
            setOnClickListener {
                optionsOpen = !optionsOpen
                updateOptions()
            }
        }
        optionsToggle.addView(label(15f, Color.WHITE).apply {
            text = str(R.string.share_options)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        optionsChevron = GlyphView(activity, Glyphs.CHEVRON_RIGHT).apply {
            color = 0x99FFFFFF.toInt()
            layoutParams = LinearLayout.LayoutParams(dp(16), dp(16))
        }
        optionsToggle.addView(optionsChevron)
        content.addView(optionsToggle)

        optionsBody = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(2), dp(16), dp(10))
            visibility = View.GONE
        }
        formatRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        for (fmt in PhotoFormat.values()) {
            val chip = TextView(activity).apply {
                textSize = 13f
                includeFontPadding = false
                gravity = Gravity.CENTER
                setPadding(dp(14), dp(7), dp(14), dp(7))
                isClickable = true
                setOnClickListener {
                    format = fmt
                    updateOptions()
                    updateHeader()
                }
                Ui.pressFeedback(this)
            }
            formatRow.addView(chip, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(8) })
            formatChips.add(fmt to chip)
        }
        optionsBody.addView(formatRow)

        qualityRow = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(10) }
        }
        qualityLabel = label(12f, 0xB3FFFFFF.toInt())
        qualityRow.addView(qualityLabel)
        qualityBar = SeekBar(activity).apply {
            min = 10
            max = 100
            progress = quality
            progressTintList = ColorStateList.valueOf(Color.WHITE)
            thumbTintList = ColorStateList.valueOf(Color.WHITE)
            progressBackgroundTintList = ColorStateList.valueOf(0x33FFFFFF)
            contentDescription = str(R.string.jpeg_quality_description)
            setPadding(0, 0, 0, 0)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, value: Int, fromUser: Boolean) {
                    quality = value.coerceIn(10, 100)
                    qualityLabel.text = str(R.string.jpeg_quality, quality)
                }

                override fun onStartTrackingTouch(sb: SeekBar?) = Unit
                override fun onStopTrackingTouch(sb: SeekBar?) = Unit
            })
        }
        qualityRow.addView(qualityBar, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
        ))
        optionsBody.addView(qualityRow)

        videoNote = label(12.5f, 0x99FFFFFF.toInt()).apply {
            text = str(R.string.share_video_original)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(8) }
        }
        optionsBody.addView(videoNote)
        content.addView(optionsBody)

        // Horizontally scrollable preview cards.
        val previewScroll = HorizontalScrollView(activity).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = View.OVER_SCROLL_NEVER
            clipToPadding = false
        }
        previewRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(dp(16), dp(4), dp(10), dp(10))
        }
        // A view for each of thousands of photos would take forever; the title
        // says how many are selected.
        for (item in allItems.take(MAX_CARDS)) {
            val card = PreviewCard(item)
            cards.add(card)
            previewRow.addView(card.root)
        }
        previewScroll.addView(previewRow)
        content.addView(previewScroll)

        // Apps row: real share targets + More.
        content.addView(label(13f, 0x99FFFFFF.toInt()).apply {
            text = str(R.string.share_apps)
            setPadding(dp(16), dp(6), dp(16), dp(6))
        })
        val appsScroll = HorizontalScrollView(activity).apply {
            isHorizontalScrollBarEnabled = false
            overScrollMode = View.OVER_SCROLL_NEVER
        }
        appsRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.TOP
            setPadding(dp(12), dp(2), dp(12), dp(8))
        }
        appsScroll.addView(appsRow)
        content.addView(appsScroll)

        // Bottom action rows.
        addAlbumRow = actionRow(Glyphs.COLLECTIONS, str(R.string.share_add_album)) { addToAlbum() }
        shareWithRow = actionRow(Glyphs.SHARE, str(R.string.share_open_with)) { prepareAndShare(null) }
        wallpaperRow = actionRow(Glyphs.LIBRARY, str(R.string.share_set_wallpaper)) { setAsWallpaper() }
        val actions = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(2), 0, 0)
            addView(addAlbumRow)
            addView(shareWithRow)
            addView(wallpaperRow)
        }
        content.addView(actions)

        scroll.addView(content)
        sheet.addView(scroll)
        sheetRoot.addView(sheet)

        // Progress overlay blocks input while files are prepared.
        preparingOverlay = FrameLayout(activity).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            setBackgroundColor(0x99000000.toInt())
            isClickable = true
            visibility = View.GONE
            addView(LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                layoutParams = FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    Gravity.CENTER,
                )
                addView(ProgressBar(activity).apply {
                    indeterminateTintList = ColorStateList.valueOf(Color.WHITE)
                }, LinearLayout.LayoutParams(dp(40), dp(40)))
                addView(label(14f, Color.WHITE).apply {
                    text = str(R.string.share_preparing)
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    ).apply { topMargin = dp(10) }
                })
            })
        }
        sheetRoot.addView(preparingOverlay)
    }

    private fun actionRow(glyph: Int, title: String, onClick: () -> Unit): LinearLayout {
        val row = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(18), 0, dp(16), 0)
            minimumHeight = dp(50)
            isClickable = true
            background = selectableBackground()
            contentDescription = title
            setOnClickListener { onClick() }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        row.addView(GlyphView(activity, glyph).apply {
            color = Color.WHITE
            layoutParams = LinearLayout.LayoutParams(dp(21), dp(21))
        })
        row.addView(label(15f, Color.WHITE).apply {
            text = title
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = dp(14)
            }
        })
        row.addView(GlyphView(activity, Glyphs.CHEVRON_RIGHT).apply {
            color = 0x66FFFFFF
            layoutParams = LinearLayout.LayoutParams(dp(15), dp(15))
        })
        return row
    }

    // ------------------------------------------------------------------
    // Preview cards

    private inner class PreviewCard(val item: PhotoItem) {
        val root = FrameLayout(activity)
        private val image = ImageView(activity)
        private val badge = FrameLayout(activity)
        private val check = GlyphView(activity, Glyphs.CHECK)
        private val durationView: TextView?

        init {
            root.layoutParams = LinearLayout.LayoutParams(dp(110), dp(166)).apply {
                marginEnd = dp(10)
            }
            root.setPadding(dp(3), dp(3), dp(3), dp(3))
            root.isClickable = true
            root.setOnClickListener { toggle(item) }
            Ui.pressFeedback(root)

            image.layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            image.scaleType = ImageView.ScaleType.CENTER_CROP
            image.setBackgroundColor(Ui.cellPlaceholder(activity))
            image.roundClip(12f)
            root.addView(image)

            badge.layoutParams = FrameLayout.LayoutParams(dp(24), dp(24), Gravity.TOP or Gravity.END).apply {
                topMargin = dp(5)
                marginEnd = dp(5)
            }
            check.layoutParams = FrameLayout.LayoutParams(dp(14), dp(14), Gravity.CENTER)
            check.color = Color.BLACK
            badge.addView(check)
            root.addView(badge)

            durationView = if (item.isVideo) {
                label(10f, Color.WHITE).apply {
                    setPadding(dp(6), dp(2), dp(6), dp(2))
                    background = Ui.rounded(activity, 0x99000000.toInt(), 8f)
                    layoutParams = FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                        Gravity.BOTTOM or Gravity.START,
                    ).apply {
                        marginStart = dp(5)
                        bottomMargin = dp(5)
                    }
                }.also { root.addView(it) }
            } else null
            refreshDuration()
            thumbLoader.into(image, item, 256)
        }

        fun refreshDuration() {
            val view = durationView ?: return
            val text = durationLabelOf(durationOf(item))
            view.text = text
            view.visibility = if (text.isBlank()) View.GONE else View.VISIBLE
        }

        fun refresh(selected: Boolean) {
            root.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(15).toFloat()
                setColor(Color.TRANSPARENT)
                setStroke(dp(3), if (selected) Color.WHITE else Color.TRANSPARENT)
            }
            if (selected) {
                badge.background = GradientDrawable().apply {
                    shape = GradientDrawable.OVAL
                    setColor(Color.WHITE)
                }
                check.visibility = View.VISIBLE
            } else {
                badge.background = GradientDrawable().apply {
                    shape = GradientDrawable.OVAL
                    setColor(0x66000000)
                    setStroke(dp(1).coerceAtLeast(1), 0xE6FFFFFF.toInt())
                }
                check.visibility = View.GONE
            }
            root.contentDescription = item.name
            root.isSelected = selected
        }
    }

    // ------------------------------------------------------------------
    // State updates

    private fun updateAll() {
        onSelectionChanged()
    }

    private fun onSelectionChanged() {
        for (card in cards) card.refresh(keyOf(card.item) in selected)
        updateHeader()
        updateOptions()
        updateApps()
        updateActions()
        ensureDurations()
        checkLocations()
    }

    /** Duration of a video item, using the lazily resolved value when known. */
    private fun durationOf(item: PhotoItem): Long {
        if (!item.isVideo) return 0L
        if (item.durationMs > 0) return item.durationMs
        synchronized(durationLock) { return resolvedDurations[keyOf(item)] ?: 0L }
    }

    /**
     * Non-MediaStore videos (direct VIEW/SAF URIs) arrive without a
     * duration.  Resolve selected ones on short-lived daemon threads so
     * the header subtitle and card badges can show it without blocking
     * the sheet.
     */
    private fun ensureDurations() {
        val missing = selectedItems().filter {
            it.isVideo && it.durationMs <= 0 && keyOf(it) !in resolvedDurations
        }
        if (missing.isEmpty()) return
        for (item in missing) {
            val key = keyOf(item)
            val shouldResolve = synchronized(durationLock) { durationPending.add(key) }
            if (!shouldResolve) continue
            val appContext = activity.applicationContext
            Thread({
                val ms = runCatching {
                    ImageDecoder.videoDurationMs(appContext, item.uri)
                }.getOrDefault(0L)
                synchronized(durationLock) {
                    resolvedDurations[key] = ms
                    durationPending.remove(key)
                }
                activity.runOnUiThread {
                    if (closed) return@runOnUiThread
                    updateHeader()
                    cards.firstOrNull { keyOf(it.item) == key }?.refreshDuration()
                }
            }, "share-duration").apply {
                isDaemon = true
                start()
            }
        }
    }

    private fun updateHeader() {
        val chosen = selectedItems()
        val photos = chosen.count { !it.isVideo }
        val videos = chosen.count { it.isVideo }
        headerTitle.text = when {
            chosen.isEmpty() -> str(R.string.share_select_hint)
            photos > 0 && videos > 0 -> str(R.string.share_items_selected, chosen.size)
            videos > 0 -> if (videos == 1) str(R.string.share_video_selected)
                else str(R.string.share_videos_selected, videos)
            else -> if (photos == 1) str(R.string.share_photo_selected)
                else str(R.string.share_photos_selected, photos)
        }
        if (chosen.isEmpty()) {
            headerSubtitle.text = ""
            headerThumb.setImageDrawable(null)
        } else {
            val totalMs = chosen.sumOf { durationOf(it) }
            val parts = ArrayList<String>(2)
            if (totalMs > 0) parts.add(durationLabelOf(totalMs))
            when (locationNotice(chosen)) {
                LocationNotice.INCLUDED -> parts.add(str(R.string.share_location_included))
                LocationNotice.POSSIBLE -> parts.add(str(R.string.share_location_possible))
                LocationNotice.NONE -> Unit
            }
            headerSubtitle.text = parts.joinToString("  ·  ")
            val primary = chosen.first()
            if (headerThumb.tag != keyOf(primary)) {
                headerThumb.tag = keyOf(primary)
                thumbLoader.into(headerThumb, primary, 128)
            }
        }
    }

    /**
     * Whether a file has a location, for those that were looked at.  Null means
     * that it could not be told.
     */
    private val locations = HashMap<String, Boolean?>()
    private var checkingLocations = false

    /** A picture that is encoded anew has no metadata, and so no location. */
    private fun isConverted(item: PhotoItem): Boolean = !item.isVideo && format != PhotoFormat.ORIGINAL

    private fun locationNotice(chosen: List<PhotoItem>): LocationNotice = noticeOf(
        chosen.filter { !isConverted(it) }.map { if (it.isVideo) null else locations[keyOf(it)] },
    )

    /**
     * Looks for a location in the selected photos, the way the recipient would:
     * where Android removes it from what the app reads, it is not in the copy.
     * One batch follows the other until all are done; until then, and for
     * videos, the notice says that there may be one.
     */
    private fun checkLocations() {
        if (checkingLocations || closed) return
        val batch = selectedItems().filter { !it.isVideo && keyOf(it) !in locations }.take(LOCATION_BATCH)
        if (batch.isEmpty()) return
        checkingLocations = true
        val appContext = activity.applicationContext
        try {
            executor.execute {
                val found = batch.map { keyOf(it) to if (closed) null else ImageDecoder.hasLocation(appContext, it.uri) }
                activity.runOnUiThread {
                    checkingLocations = false
                    if (closed) return@runOnUiThread
                    locations.putAll(found)
                    updateHeader()
                    checkLocations()
                }
            }
        } catch (_: java.util.concurrent.RejectedExecutionException) {
            checkingLocations = false
        }
    }

    private fun updateFormatChips() {
        for ((fmt, chip) in formatChips) {
            val active = fmt == format
            chip.text = when (fmt) {
                PhotoFormat.JPEG -> str(R.string.share_format_jpeg)
                PhotoFormat.PNG -> str(R.string.share_format_png)
                PhotoFormat.ORIGINAL -> str(R.string.share_format_original)
            }
            chip.setTextColor(if (active) Color.BLACK else Color.WHITE)
            chip.background = Ui.rounded(activity, if (active) Color.WHITE else 0x26FFFFFF, 15f)
        }
    }

    private fun updateOptions() {
        val chosen = selectedItems()
        val hasPhoto = chosen.any { !it.isVideo }
        val hasVideo = chosen.any { it.isVideo }
        optionsBody.visibility = if (optionsOpen) View.VISIBLE else View.GONE
        optionsChevron.rotation = if (optionsOpen) 90f else 0f
        formatRow.visibility = if (hasPhoto) View.VISIBLE else View.GONE
        qualityRow.visibility = if (hasPhoto && format == PhotoFormat.JPEG) View.VISIBLE else View.GONE
        videoNote.visibility = if (hasVideo) View.VISIBLE else View.GONE
        updateFormatChips()
        qualityLabel.text = str(R.string.jpeg_quality, quality)
        if (qualityBar.progress != quality) qualityBar.progress = quality
    }

    private fun updateActions() {
        val enabled = selectedItems().isNotEmpty()
        for (row in listOf(addAlbumRow, shareWithRow)) {
            row.isEnabled = enabled
            row.alpha = if (enabled) 1f else 0.4f
        }
        val single = selectedItems().let { if (it.size == 1 && !it[0].isVideo) it[0] else null }
        wallpaperRow.visibility = if (single != null) View.VISIBLE else View.GONE
        wallpaperRow.isEnabled = single != null
        wallpaperRow.alpha = if (single != null) 1f else 0.4f
    }

    private fun updatePreparing() {
        if (!::preparingOverlay.isInitialized) return
        preparingOverlay.visibility = if (preparing) View.VISIBLE else View.GONE
        dialog.setCancelable(!preparing)
        dialog.setCanceledOnTouchOutside(!preparing)
    }

    private fun toggle(item: PhotoItem) {
        if (preparing) return
        val key = keyOf(item)
        if (key in selected) {
            // Keep at least one item so every action stays meaningful.
            if (selected.size <= 1) return
            selected.remove(key)
        } else {
            selected.add(key)
        }
        onSelectionChanged()
    }

    private fun selectedItems(): List<PhotoItem> =
        allItems.filter { keyOf(it) in selected }

    // ------------------------------------------------------------------
    // Share target discovery

    private fun shareMime(chosen: List<PhotoItem>): String {
        val anyPhoto = chosen.any { !it.isVideo }
        val anyVideo = chosen.any { it.isVideo }
        return when {
            anyPhoto && anyVideo -> "*/*"
            anyVideo -> "video/*"
            else -> "image/*"
        }
    }

    private fun shareAction(count: Int): String =
        if (count == 1) Intent.ACTION_SEND else Intent.ACTION_SEND_MULTIPLE

    private fun targetsFor(action: String, mime: String): List<ShareTarget> {
        val cacheKey = "$action|$mime"
        targetCache[cacheKey]?.let { return it }
        val pm = activity.packageManager
        val resolved = runCatching {
            pm.queryIntentActivities(Intent(action).apply { type = mime }, PackageManager.MATCH_DEFAULT_ONLY)
        }.getOrDefault(emptyList())
        val targets = ArrayList<ShareTarget>()
        val seen = HashSet<String>()
        for (info in resolved) {
            val ai = info.activityInfo ?: continue
            val pkg = ai.packageName ?: continue
            if (pkg == activity.packageName) continue
            val cls = ai.name ?: continue
            val dedupe = "$pkg/$cls"
            if (!seen.add(dedupe)) continue
            val label = runCatching { info.loadLabel(pm).toString() }.getOrDefault(pkg)
            val icon = runCatching { info.loadIcon(pm) }.getOrNull()
            targets.add(ShareTarget(pkg, cls, label, icon))
            if (targets.size >= MAX_APP_TILES) break
        }
        targetCache[cacheKey] = targets
        return targets
    }

    private fun updateApps() {
        appsRow.removeAllViews()
        val chosen = selectedItems()
        val action = shareAction(chosen.size)
        val mime = if (chosen.isEmpty()) "*/*" else shareMime(chosen)
        if (chosen.isNotEmpty()) {
            for (target in targetsFor(action, mime)) {
                appsRow.addView(appTile(target))
            }
        }
        appsRow.addView(moreTile())
    }

    private fun appTile(target: ShareTarget): LinearLayout {
        val tile = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(dp(74), ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginStart = dp(2)
                marginEnd = dp(2)
            }
            isClickable = true
            contentDescription = target.label
            setOnClickListener { prepareAndShare(target) }
            Ui.pressFeedback(this)
        }
        tile.addView(ImageView(activity).apply {
            layoutParams = LinearLayout.LayoutParams(dp(56), dp(56))
            scaleType = ImageView.ScaleType.FIT_CENTER
            background = Ui.rounded(activity, 0x26FFFFFF, 14f)
            roundClip(14f)
            target.icon?.let { setImageDrawable(it) }
        })
        tile.addView(label(11f, 0xE6FFFFFF.toInt()).apply {
            text = target.label
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(6) }
        })
        return tile
    }

    private fun moreTile(): LinearLayout {
        val tile = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(dp(74), ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginStart = dp(2)
                marginEnd = dp(2)
            }
            isClickable = true
            contentDescription = str(R.string.share_more_apps)
            setOnClickListener { prepareAndShare(null) }
            Ui.pressFeedback(this)
        }
        tile.addView(FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(dp(56), dp(56))
            background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(0x33FFFFFF)
                setStroke(dp(1).coerceAtLeast(1), 0x66FFFFFF)
            }
            addView(GlyphView(activity, Glyphs.MORE).apply {
                color = Color.WHITE
                layoutParams = FrameLayout.LayoutParams(dp(24), dp(24), Gravity.CENTER)
            })
        })
        tile.addView(label(11f, 0xE6FFFFFF.toInt()).apply {
            text = str(R.string.share_more_apps)
            gravity = Gravity.CENTER
            maxLines = 1
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(6) }
        })
        return tile
    }

    // ------------------------------------------------------------------
    // Preparing, sharing, saving

    private fun prepareAndShare(target: ShareTarget?) {
        if (preparing || closed) return
        val chosen = selectedItems()
        if (chosen.isEmpty()) return
        preparing = true
        updatePreparing()
        val ts = System.currentTimeMillis()
        executor.execute {
            var uris: ArrayList<Uri>? = null
            var mime = "*/*"
            try {
                val dir = ShareCacheProvider.sharedDir(activity)
                pruneOld(dir)
                val list = ArrayList<Uri>(chosen.size)
                for ((i, item) in chosen.withIndex()) {
                    val file = prepareFile(item, i, dir, ts) ?: throw IOException("prepare failed")
                    list.add(ShareCacheProvider.uriFor(activity, file))
                }
                uris = list
                mime = shareMime(chosen)
            } catch (_: Throwable) {
                uris = null
            }
            val result = uris
            val resultMime = mime
            activity.runOnUiThread {
                preparing = false
                updatePreparing()
                if (closed || activity.isFinishing || activity.isDestroyed) return@runOnUiThread
                if (result == null || result.isEmpty()) {
                    Toast.makeText(
                        activity.applicationContext, str(R.string.share_failed), Toast.LENGTH_SHORT,
                    ).show()
                } else {
                    launchShare(result, resultMime, chosen.size, target)
                }
            }
        }
    }

    private fun launchShare(uris: ArrayList<Uri>, mime: String, count: Int, target: ShareTarget?) {
        val send = Intent(shareAction(count)).apply {
            type = mime
            if (count == 1) {
                putExtra(Intent.EXTRA_STREAM, uris[0])
            } else {
                putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
            }
            clipData = ClipData.newUri(activity.contentResolver, "shared", uris[0]).apply {
                for (i in 1 until uris.size) addItem(ClipData.Item(uris[i]))
            }
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val direct = if (target != null) {
            Intent(send).apply {
                component = ComponentName(target.pkg, target.cls)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
        } else null
        dismissSheet()
        try {
            if (direct != null) {
                activity.startActivity(direct)
            } else {
                startChooser(send)
            }
        } catch (_: Throwable) {
            if (direct != null) {
                try {
                    startChooser(send)
                    return
                } catch (_: Throwable) {
                    // fall through to the failure toast
                }
            }
            Toast.makeText(
                activity.applicationContext, str(R.string.share_failed), Toast.LENGTH_SHORT,
            ).show()
        }
    }

    private fun startChooser(send: Intent) {
        val chooser = Intent.createChooser(send, str(R.string.share_app_chooser)).apply {
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        activity.startActivity(chooser)
    }

    /**
     * Prepares one selected item into `cache/shared/share-<ts>-<i>.<ext>`.
     * Photos are encoded with `oc-image` when JPEG or PNG is chosen; the
     * viewer's current one is decoded already.  Videos, and photos as
     * "Original", are copied byte for byte.
     */
    private fun prepareFile(item: PhotoItem, index: Int, dir: File, ts: Long): File? {
        val currentKey = currentItem?.let { keyOf(it) }
        val bitmap = currentBitmap
        if (bitmap != null && !item.isVideo && keyOf(item) == currentKey) {
            when (format) {
                PhotoFormat.JPEG -> return writeEncoded(bitmap, dir, ts, index, "jpg", jpeg = true, quality)
                PhotoFormat.PNG -> return writeEncoded(bitmap, dir, ts, index, "png", jpeg = false, quality = 100)
                PhotoFormat.ORIGINAL -> {
                    runCatching { copyOriginal(item, dir, ts, index) }.getOrNull()?.let { return it }
                    // No readable original: fall back to the decoded pixels.
                    return writeEncoded(bitmap, dir, ts, index, "png", jpeg = false, quality = 100)
                }
            }
        }
        if (!isConverted(item)) return copyOriginal(item, dir, ts, index)
        val decoded = ImageDecoder.decodeFull(activity, item.uri, item.mime, HeicNative()).bitmap
        try {
            val jpeg = format == PhotoFormat.JPEG
            return writeEncoded(decoded, dir, ts, index, if (jpeg) "jpg" else "png", jpeg, quality)
        } finally {
            decoded.recycle()
        }
    }

    private fun writeEncoded(
        bitmap: Bitmap,
        dir: File,
        ts: Long,
        index: Int,
        ext: String,
        jpeg: Boolean,
        quality: Int,
    ): File? {
        val image = ImageNative()
        val bytes = if (jpeg) image.encodeJpeg(bitmap, quality) else image.encodePng(bitmap)
        val file = File(dir, "share-$ts-$index.$ext")
        FileOutputStream(file).use { out -> out.write(bytes) }
        return file
    }

    private fun copyOriginal(item: PhotoItem, dir: File, ts: Long, index: Int): File? {
        val ext = extensionOf(item)
        val file = File(dir, "share-$ts-$index.$ext")
        MediaAccess.openForCopy(activity, item.uri).use { ins ->
            FileOutputStream(file).use { out -> ins.copyTo(out, 64 * 1024) }
        }
        return file
    }

    private fun extensionOf(item: PhotoItem): String {
        val fromName = item.name.substringAfterLast('.', "").lowercase()
        if (fromName.matches(Regex("[a-z0-9]{1,8}"))) return fromName
        val fromMime = item.mime.substringAfter('/', "").substringBefore('+').lowercase()
        return when (fromMime) {
            "jpeg" -> "jpg"
            "png", "webp", "gif", "heic", "heif", "avif",
            "mp4", "m4v", "mov", "mkv", "webm", "3gp" -> fromMime
            else -> if (item.isVideo) "mp4" else "jpg"
        }
    }

    private fun pruneOld(dir: File) {
        val cutoff = System.currentTimeMillis() - 24L * 60 * 60 * 1000
        val files = dir.listFiles() ?: return
        for (file in files) {
            if (file.isFile && file.name.startsWith("share-") && file.lastModified() < cutoff) {
                runCatching { file.delete() }
            }
        }
    }

    private fun addToAlbum() {
        if (preparing || closed) return
        val chosen = selectedItems()
        if (chosen.isEmpty()) return
        preparing = true
        updatePreparing()
        val ts = System.currentTimeMillis()
        executor.execute {
            var saved = 0
            try {
                val dir = ShareCacheProvider.sharedDir(activity)
                pruneOld(dir)
                for ((i, item) in chosen.withIndex()) {
                    val file = runCatching { prepareFile(item, i, dir, ts) }.getOrNull() ?: continue
                    try {
                        if (saveToMediaStore(item, file)) saved++
                    } catch (_: Throwable) {
                        // Keep saving the remaining items.
                    } finally {
                        runCatching { file.delete() }
                    }
                }
            } catch (_: Throwable) {
                // Report whatever was saved below.
            }
            val count = saved
            activity.runOnUiThread {
                preparing = false
                updatePreparing()
                if (closed || activity.isFinishing || activity.isDestroyed) return@runOnUiThread
                if (count > 0) {
                    dismissSheet()
                    Toast.makeText(
                        activity.applicationContext,
                        str(R.string.share_saved_count, count),
                        Toast.LENGTH_LONG,
                    ).show()
                } else {
                    Toast.makeText(
                        activity.applicationContext,
                        str(R.string.share_save_failed),
                        Toast.LENGTH_LONG,
                    ).show()
                }
            }
        }
    }

    private fun saveToMediaStore(item: PhotoItem, file: File): Boolean {
        val isVideo = item.isVideo
        val ext = file.extension.lowercase().ifEmpty { if (isVideo) "mp4" else "jpg" }
        val mime = ShareCacheProvider.mimeForExtension(ext)
        val base = item.name.substringBeforeLast('.').ifBlank { "photo" }
            .replace(Regex("[^A-Za-z0-9._-]"), "_")
        val displayName = "$base.$ext"
        if (Build.VERSION.SDK_INT >= 29) {
            val resolver = activity.contentResolver
            val collection = if (isVideo) {
                MediaStore.Video.Media.EXTERNAL_CONTENT_URI
            } else {
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI
            }
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, displayName)
                put(MediaStore.MediaColumns.MIME_TYPE, mime)
                put(
                    MediaStore.MediaColumns.RELATIVE_PATH,
                    if (isVideo) "Movies/OpenCodecs" else "Pictures/OpenCodecs",
                )
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val uri = resolver.insert(collection, values) ?: return false
            return try {
                resolver.openOutputStream(uri)?.use { out ->
                    file.inputStream().use { ins -> ins.copyTo(out, 64 * 1024) }
                } ?: throw IOException("MediaStore output stream unavailable")
                val done = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
                resolver.update(uri, done, null, null)
                true
            } catch (e: Throwable) {
                runCatching { resolver.delete(uri, null, null) }
                false
            }
        }
        // API 26-28: write directly and ask the media scanner to index it.
        @Suppress("DEPRECATION")
        val publicDir = Environment.getExternalStoragePublicDirectory(
            if (isVideo) Environment.DIRECTORY_MOVIES else Environment.DIRECTORY_PICTURES,
        )
        val dir = File(publicDir, "OpenCodecs").apply { mkdirs() }
        val dest = uniqueFile(dir, base, ext)
        file.inputStream().use { ins -> dest.outputStream().use { out -> ins.copyTo(out, 64 * 1024) } }
        MediaScannerConnection.scanFile(activity, arrayOf(dest.absolutePath), arrayOf(mime), null)
        return true
    }

    private fun uniqueFile(dir: File, base: String, ext: String): File {
        var file = File(dir, "$base.$ext")
        var n = 1
        while (file.exists()) {
            file = File(dir, "${base}_$n.$ext")
            n++
        }
        return file
    }

    private fun setAsWallpaper() {
        if (preparing || closed) return
        val chosen = selectedItems()
        if (chosen.size != 1 || chosen[0].isVideo) return
        val item = chosen[0]
        val currentKey = currentItem?.let { keyOf(it) }
        val captured = if (keyOf(item) == currentKey) currentBitmap else null
        preparing = true
        updatePreparing()
        executor.execute {
            var ok = false
            var decoded: Bitmap? = null
            try {
                val bmp = captured ?: ImageDecoder.decodeFull(
                    activity, item.uri, item.mime, HeicNative(),
                ).bitmap.also { decoded = it }
                WallpaperManager.getInstance(activity.applicationContext).setBitmap(bmp)
                ok = true
            } catch (_: Throwable) {
                ok = false
            }
            runCatching { decoded?.recycle() }
            val success = ok
            activity.runOnUiThread {
                preparing = false
                updatePreparing()
                if (closed || activity.isFinishing || activity.isDestroyed) return@runOnUiThread
                Toast.makeText(
                    activity.applicationContext,
                    str(if (success) R.string.wallpaper_done else R.string.wallpaper_failed),
                    Toast.LENGTH_LONG,
                ).show()
                if (success) dismissSheet()
            }
        }
    }

    // ------------------------------------------------------------------
    // Dismissal

    private fun dismissSheet() {
        if (closed) return
        closed = true
        runCatching { dialog.dismiss() }
        runCatching { executor.shutdown() }
    }

    companion object {
        private const val MAX_APP_TILES = 12
        private const val MAX_CARDS = 60
        private const val LOCATION_BATCH = 20

        private fun keyOf(item: PhotoItem): String = item.uri.toString()
    }
}
