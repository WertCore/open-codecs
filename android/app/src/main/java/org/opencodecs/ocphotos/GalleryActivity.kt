package org.opencodecs.ocphotos

import android.Manifest
import android.app.Activity
import android.app.ActivityOptions
import android.app.AlertDialog
import android.app.PendingIntent
import android.content.Intent
import android.content.res.Configuration
import android.database.ContentObserver
import android.content.pm.PackageManager
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.ViewGroup
import android.widget.BaseAdapter
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ListView
import android.widget.TextView
import android.widget.Toast
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException

/**
 * OC Photos library screen (the launcher activity): an iPhone
 * Photos-style tabbed gallery over MediaStore plus SAF imports.
 *
 * Tabs: **Library** (Years / Months / All Photos segmented pill,
 * date-grouped grid, pinch to change column density, long-press
 * selection mode), **Albums** (2-up album cards: Favorites, Recents,
 * HEIC / JPEG / PNG / WebP-GIF media types, Saved by OC Photos,
 * Screenshots) and **Search** (name/date/album text filter).  Tapping
 * a photo opens [ViewerActivity] with the current filtered list as the
 * swipe queue, handed over via [PhotoQueue] instead of Intent extras
 * (a large library exceeds the Binder transaction limit).
 *
 * Framework widgets only (ListView rows of recycled ImageViews): no
 * RecyclerView, no AndroidX.  All thumbnail/decode work runs on the
 * [ThumbLoader] pool or a single-thread executor; nothing decodes on
 * the main thread.
 */
class GalleryActivity : Activity() {

    private val loadExecutor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private lateinit var thumbLoader: ThumbLoader
    private lateinit var repository: PhotoRepository

    private lateinit var titleView: TextView
    private lateinit var titleBack: FrameLayout
    private lateinit var titleBar: LinearLayout
    private lateinit var headerWrapper: LinearLayout
    private lateinit var blurView: BackdropBlurView
    private lateinit var tabBlurView: BackdropBlurView
    private lateinit var searchBlurView: BackdropBlurView
    private lateinit var compactLibBlurView: BackdropBlurView
    private lateinit var compactSegBlurView: BackdropBlurView
    private lateinit var fullGroup: android.widget.FrameLayout
    private lateinit var compactRow: LinearLayout
    /** Currently shown bottom-bar state; false = Library / Collections tabs. */
    private var bottomCompact = false
    private val blurRefresh = Runnable {
        if (::blurView.isInitialized) blurView.markDirty()
        if (::tabBlurView.isInitialized) tabBlurView.markDirty()
        if (::searchBlurView.isInitialized) searchBlurView.markDirty()
        if (::compactLibBlurView.isInitialized) compactLibBlurView.markDirty()
        if (::compactSegBlurView.isInitialized) compactSegBlurView.markDirty()
    }
    private lateinit var selectButton: TextView
    private lateinit var menuButton: LinearLayout
    /** These two take the places of the menu and [selectButton] while selecting. */
    private lateinit var selectAllButton: TextView
    private lateinit var cancelButton: TextView
    private lateinit var segmentRow: LinearLayout
    private lateinit var segYears: TextView
    private lateinit var segMonths: TextView
    private lateinit var segAll: TextView
    private lateinit var albumBar: LinearLayout
    /** Says that the app sees only some of the photos. */
    private lateinit var accessBar: LinearLayout
    private lateinit var albumBarText: TextView
    private lateinit var searchBar: LinearLayout
    private lateinit var searchInput: EditText
    private lateinit var selectionBar: LinearLayout
    private lateinit var selectionScroll: View
    private lateinit var selectionFavorite: View
    private lateinit var selectionShare: View
    private lateinit var selectionRestore: View
    private lateinit var selectionCount: TextView
    private lateinit var listView: ListView
    private lateinit var contentFrame: android.widget.FrameLayout
    private lateinit var tabWrapper: LinearLayout
    private lateinit var emptyView: LinearLayout
    private lateinit var emptyTitle: TextView
    private lateinit var emptyBody: TextView
    private lateinit var grantButton: TextView
    private lateinit var emptyOpen: TextView
    private lateinit var loadingView: View
    private var loadedOnce = false
    private lateinit var tabBar: LinearLayout
    private lateinit var tabLibrary: LinearLayout
    private lateinit var tabCollections: LinearLayout
    private lateinit var searchCancel: TextView

    private enum class Tab { LIBRARY, COLLECTIONS, SEARCH }
    private enum class Segment { YEARS, MONTHS, ALL }

    private var tab = Tab.LIBRARY
    private var segment = Segment.ALL
    private var albumKind: AlbumKind? = null
    /** Folder of an album of kind [AlbumKind.FOLDER]. */
    private var albumFolder: String? = null
    private var filterYear: Int? = null
    /** As [MonthIndex] counts them. */
    private var filterMonth: Int? = null
    private var searchQuery = ""
    private var searchOpen = false

    /** Sliding selection indicator behind the Years/Months/All pill. */
    private lateinit var segmentTrack: android.widget.FrameLayout
    private lateinit var segmentIndicator: View

    /** True while a segment change crossfades the grid (suppresses re-entry). */
    private var switchingSegment = false

    private var densityScale = 1f
    private val pinchDetector by lazy {
        ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScaleBegin(detector: ScaleGestureDetector): Boolean {
                densityScale = 1f
                if (::listView.isInitialized) listView.cancelLongPress()
                return true
            }

            override fun onScale(detector: ScaleGestureDetector): Boolean {
                if (::listView.isInitialized) listView.cancelLongPress()
                densityScale *= detector.scaleFactor
                // iPhone Photos: spreading zooms in (fewer, larger tiles),
                // pinching in zooms out (more images in the grid).
                val nextCols = when {
                    densityScale > 1.30f && cols > columns.min -> cols - 1
                    densityScale < 0.72f && cols < columns.max -> cols + 1
                    else -> cols
                }
                if (nextCols != cols) {
                    cols = nextCols
                    densityScale = 1f
                    listView.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    applyGridDensity()
                }
                return true
            }
        })
    }

    private var cols: Int = 3
    private var windowWidthDp = 0
    private var allItems: List<PhotoItem> = emptyList()
    private var trashedItems: List<PhotoItem> = emptyList()
    private var currentList: List<PhotoItem> = emptyList()
    private var favorites: Set<String> = emptySet()
    private var rows: List<Row> = emptyList()
    private var reloadGeneration = 0

    private var selectionMode = false
    /** True from the second finger down until every pointer lifts. */
    private var multiTouchActive = false
    /** True when the current gesture began inside the photo grid. */
    private var pinchAllowed = false
    /** Touch position/drag tracking so a pull at the top still collapses the bar. */
    private var bottomTouchDownY = 0f
    private var bottomTouchTracking = false
    private val bottomTouchSlop by lazy {
        android.view.ViewConfiguration.get(this).scaledTouchSlop
    }
    private val gridRect = android.graphics.Rect()
    private val selectedUris = LinkedHashSet<String>()

    /** Video lengths measured for items whose row carried no DURATION. */
    private val durationCache = java.util.concurrent.ConcurrentHashMap<String, Long>()

    private val isNight: Boolean get() = Ui.isNight(this)
    private val fgColor: Int get() = Ui.text(this)
    private val subColor: Int get() = Ui.subtext(this)
    private val barColor: Int get() = Ui.bar(this)
    private val accentColor: Int get() = Ui.accent(this)
    private val placeholderColor: Int get() = Ui.cellPlaceholder(this)

    private sealed class Row {
        data class Header(val text: String) : Row()
        /** [first] is the position of the first item in [currentList]. */
        data class PhotoRow(val items: List<PhotoItem>, val first: Int) : Row()
        data class TileRow(val tile: Tile) : Row()
        data class AlbumCards(val albums: List<AlbumCard>) : Row()
        data class UtilityRow(val utility: Utility) : Row()
        data class SectionHeader(val text: String) : Row()
    }

    private data class Tile(
        val label: String,
        val subLabel: String,
        val rep: PhotoItem?,
        val year: Int?,
        val month: Int?,
    )

    private data class AlbumCard(
        val kind: AlbumKind,
        val title: String,
        val count: Int,
        val rep: PhotoItem?,
        val folder: String? = null,
    )

    private data class Utility(val title: String, val count: Int, val glyph: Int, val kind: AlbumKind?)

    private enum class AlbumKind { FAVORITES, RECENTS, SAVED, SCREENSHOTS, ALL, CAPTURED, SHARED, MEDIA_PHOTOS, MEDIA_VIDEOS, MEDIA_GIFS, FOLDER, DELETED }

    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                multiTouchActive = false
                pinchAllowed = false
                if (::listView.isInitialized && listView.getGlobalVisibleRect(gridRect)) {
                    pinchAllowed = gridRect.contains(ev.rawX.toInt(), ev.rawY.toInt())
                }
                bottomTouchDownY = ev.rawY
                bottomTouchTracking = pinchAllowed
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                multiTouchActive = true
                bottomTouchTracking = false
                // Cancel any pending long press before the second finger
                // reaches the grid; a slow pinch must never select a photo.
                if (::listView.isInitialized) listView.cancelLongPress()
            }
            MotionEvent.ACTION_MOVE -> {
                if (bottomTouchTracking && ev.pointerCount == 1 &&
                    kotlin.math.abs(ev.rawY - bottomTouchDownY) > bottomTouchSlop) {
                    bottomTouchTracking = false
                    // Any grid drag (up or down, even an overscroll pull at the
                    // very top) collapses the tabs to the segment capsule.
                    setBottomCompact(true)
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                bottomTouchTracking = false
                if (ev.actionMasked == MotionEvent.ACTION_CANCEL || ev.pointerCount <= 1) {
                    multiTouchActive = false
                    pinchAllowed = false
                }
            }
        }
        // Cells are clickable, so a ListView OnTouchListener never sees the
        // whole gesture; feed the scale detector at the activity dispatch
        // level while the gesture stays inside the grid.
        if (pinchAllowed) pinchDetector.onTouchEvent(ev)
        if (::listView.isInitialized && handleDragSelection(ev)) return true
        return super.dispatchTouchEvent(ev)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        repository = PhotoRepository(applicationContext)
        thumbLoader = ThumbLoader.get(this)
        // Re-blur the header once freshly decoded thumbnails finish fading in.
        thumbLoader.onPublished = {
            mainHandler.removeCallbacks(blurRefresh)
            mainHandler.postDelayed(blurRefresh, 200L)
        }
        cols = columns.usual
        windowWidthDp = resources.configuration.screenWidthDp
        savedInstanceState?.let { restore(it) }
        buildUi()
        // onResume follows, and loads the library.
        contentResolver.registerContentObserver(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI, true, libraryObserver,
        )
        contentResolver.registerContentObserver(
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI, true, libraryObserver,
        )
    }

    private val columns: ColumnRange get() = ColumnRange(resources.configuration.screenWidthDp)

    /** Set when the library may have changed since it was loaded. */
    private var libraryStale = true
    private var loadedWithPermission = false
    private var resumed = false
    private val reloadLater = Runnable { if (resumed && libraryStale) reloadItems() }

    /** A burst of changes, as during a sync, reloads once it has calmed down. */
    private val libraryObserver = object : ContentObserver(mainHandler) {
        override fun onChange(selfChange: Boolean) {
            libraryStale = true
            mainHandler.removeCallbacks(reloadLater)
            mainHandler.postDelayed(reloadLater, 700L)
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putInt(STATE_COLUMNS, cols)
        outState.putString(STATE_TAB, tab.name)
        outState.putString(STATE_SEGMENT, segment.name)
        outState.putString(STATE_ALBUM, albumKind?.name)
        outState.putString(STATE_FOLDER, albumFolder)
        outState.putString(STATE_QUERY, searchQuery)
        filterYear?.let { outState.putInt(STATE_YEAR, it) }
        filterMonth?.let { outState.putInt(STATE_MONTH, it) }
        if (::listView.isInitialized) outState.putInt(STATE_POSITION, listView.firstVisiblePosition)
    }

    private fun restore(state: Bundle) {
        cols = state.getInt(STATE_COLUMNS, cols).coerceIn(columns.min, columns.max)
        tab = Tab.values().firstOrNull { it.name == state.getString(STATE_TAB) } ?: tab
        segment = Segment.values().firstOrNull { it.name == state.getString(STATE_SEGMENT) } ?: segment
        albumKind = AlbumKind.values().firstOrNull { it.name == state.getString(STATE_ALBUM) }
        albumFolder = state.getString(STATE_FOLDER)
        searchQuery = state.getString(STATE_QUERY).orEmpty()
        filterYear = state.getInt(STATE_YEAR, -1).takeIf { it >= 0 }
        filterMonth = state.getInt(STATE_MONTH, -1).takeIf { it >= 0 }
        restoredPosition = state.getInt(STATE_POSITION, 0)
    }

    /** Row to scroll to once the library is there, after the activity was recreated. */
    private var restoredPosition = 0

    /** The activity handles rotation itself. */
    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        if (!::listView.isInitialized) return
        // Photos keep about the size that the user has chosen.
        cols = columns.forCellOf(windowWidthDp.toFloat() / cols)
        windowWidthDp = newConfig.screenWidthDp
        listView.post { applyGridDensity() }
    }

    override fun onResume() {
        super.onResume()
        // Returning from the viewer's immersive mode must restore the
        // system bars over the gallery's edge-to-edge background.
        Ui.setSystemBarsHidden(this, false, isNight)
        resumed = true
        followViewer()
        if (libraryStale || loadedWithPermission != hasMediaPermission()) {
            reloadItems()
        } else {
            // The viewer can have changed these.
            val current = repository.favoriteUris()
            if (current != favorites) {
                favorites = current
                rebuildRows()
            }
        }
    }

    override fun onPause() {
        resumed = false
        super.onPause()
    }

    override fun onDestroy() {
        contentResolver.unregisterContentObserver(libraryObserver)
        mainHandler.removeCallbacksAndMessages(null)
        thumbLoader.onPublished = null
        loadExecutor.shutdownNow()
        super.onDestroy()
    }

    // ------------------------------------------------------------------
    // UI

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Ui.background(this@GalleryActivity))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }
        Ui.edgeToEdge(this)
        // The header floats over the photo grid as a translucent bar
        // (like iOS Photos): content scrolls beneath it and shows through.
        headerWrapper = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Ui.headerFill(this@GalleryActivity))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP,
            )
            isClickable = true
        }
        Ui.padForBars(headerWrapper, padTop = true)

        titleBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(6), dp(8), dp(6))
        }
        titleBack = FrameLayout(this).apply {
            contentDescription = getString(R.string.back)
            visibility = View.GONE
            addView(GlyphView(this@GalleryActivity, Glyphs.CHEVRON_LEFT).apply {
                color = accentColor
                layoutParams = FrameLayout.LayoutParams(dp(22), dp(22), Gravity.CENTER)
            })
            layoutParams = LinearLayout.LayoutParams(dp(48), dp(48)).apply { marginStart = -dp(14) }
            Ui.pressFeedback(this)
            setOnClickListener { closeAlbumFilter() }
        }
        titleBar.addView(titleBack)
        titleView = TextView(this).apply {
            text = getString(R.string.tab_library)
            setTextColor(fgColor)
            Ui.barTextSize(this, 32f)
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            contentDescription = getString(R.string.tab_library)
        }
        menuButton = pillIconButton(Glyphs.MENU, getString(R.string.more)) { showOverflowMenu() }
        selectButton = pillTextButton(getString(R.string.select), true) { enterSelection(null) }.apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginStart = dp(8) }
        }
        titleBar.addView(titleView)
        selectAllButton = pillTextButton(getString(R.string.select_all), true) { toggleSelectAll() }
        cancelButton = pillTextButton(getString(R.string.cancel), true) { exitSelection() }.apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginStart = dp(8) }
        }
        titleBar.addView(menuButton)
        titleBar.addView(selectButton)
        titleBar.addView(selectAllButton)
        titleBar.addView(cancelButton)
        headerWrapper.addView(titleBar)

        segmentRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        segmentTrack = android.widget.FrameLayout(this).apply {
            // Sits inside the frosted segment capsule, so no second glass rim.
            setPadding(dp(2), dp(2), dp(2), dp(2))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        segmentIndicator = View(this).apply {
            // Match the 24dp corner radius of the segment capsule itself.
            background = Ui.indicatorPill(this@GalleryActivity, 24f)
            // No elevation here: a raised pill draws above the button
            // labels (Z-order) and hides the selected text.
        }
        val segmentButtons = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        segYears = segmentButton(getString(R.string.seg_years)) { setSegment(Segment.YEARS) }
        segMonths = segmentButton(getString(R.string.seg_months)) { setSegment(Segment.MONTHS) }
        segAll = segmentButton(getString(R.string.seg_all)) { setSegment(Segment.ALL) }
        segmentButtons.addView(segYears)
        segmentButtons.addView(segMonths)
        segmentButtons.addView(segAll)
        segmentTrack.addView(segmentIndicator, android.widget.FrameLayout.LayoutParams(0, 0))
        segmentTrack.addView(segmentButtons)
        segmentRow.addView(segmentTrack)
        // The Years / Months / All switcher lives in the compact bottom
        // capsule shown while the Library grid is scrolled (iPhone Photos).

        albumBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), 0, dp(8), dp(4))
            visibility = View.GONE
        }
        albumBarText = TextView(this).apply {
            setTextColor(accentColor)
            textSize = 14f
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        val clearFilter = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            contentDescription = getString(R.string.close)
            minimumWidth = dp(48)
            minimumHeight = dp(48)
            addView(GlyphView(this@GalleryActivity, Glyphs.CLOSE).apply {
                color = accentColor
                layoutParams = LinearLayout.LayoutParams(dp(18), dp(18))
            })
            setOnClickListener {
                albumKind = null; filterYear = null; filterMonth = null; rebuildRows()
            }
        }
        albumBar.addView(albumBarText)
        albumBar.addView(clearFilter)
        headerWrapper.addView(albumBar)

        accessBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), 0, dp(8), dp(4))
            visibility = View.GONE
            addView(TextView(this@GalleryActivity).apply {
                text = getString(R.string.partial_access)
                setTextColor(subColor)
                textSize = 14f
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            })
            addView(TextView(this@GalleryActivity).apply {
                text = getString(R.string.partial_access_change)
                setTextColor(accentColor)
                textSize = 14f
                gravity = Gravity.CENTER
                minHeight = dp(48)
                setPadding(dp(12), 0, dp(8), 0)
                Ui.pressFeedback(this)
                // The system shows its picker again.
                setOnClickListener { requestMediaPermission() }
            })
        }
        headerWrapper.addView(accessBar)

        searchBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(2), dp(8), dp(8))
            visibility = View.GONE
        }
        searchInput = EditText(this).apply {
            hint = getString(R.string.search_hint)
            contentDescription = getString(R.string.tab_search)
            setTextColor(fgColor)
            setHintTextColor(subColor)
            textSize = 16f
            inputType = android.text.InputType.TYPE_CLASS_TEXT
            maxLines = 1
            minHeight = dp(48)
            setPadding(dp(14), 0, dp(14), 0)
            background = Ui.rounded(this@GalleryActivity, Ui.pillTrack(this@GalleryActivity), 10f)
            layoutParams = LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f,
            )
            addTextChangedListener(object : TextWatcher {
                override fun afterTextChanged(s: Editable?) {
                    searchQuery = s?.toString()?.trim().orEmpty()
                    scheduleSearchRebuild()
                }
                override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
                override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
            })
        }
        searchCancel = TextView(this).apply {
            text = getString(R.string.cancel)
            contentDescription = getString(R.string.cancel)
            setTextColor(accentColor)
            textSize = 16f
            gravity = Gravity.CENTER
            minHeight = dp(48)
            setPadding(dp(14), 0, dp(14), 0)
            setOnClickListener { closeSearch() }
        }
        searchBar.addView(searchInput)
        searchBar.addView(searchCancel)
        headerWrapper.addView(searchBar)

        val contentHost = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f,
            )
        }
        contentFrame = android.widget.FrameLayout(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }
        val listBottomPad = dp(88)
        listView = ListView(this).apply {
            divider = null
            cacheColorHint = Color.TRANSPARENT
            contentDescription = getString(R.string.grid_density_description)
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_YES
            layoutParams = android.widget.FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            // Content scrolls under the translucent header and floating tab bar.
            clipToPadding = false
            setPadding(0, 0, 0, listBottomPad)
            adapter = RowAdapter()
            onItemClickListener = null // cell clicks are handled per-view in the adapter
        }
        contentFrame.addView(listView)

        emptyView = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(dp(32), dp(32), dp(32), dp(32))
            layoutParams = android.widget.FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            visibility = View.GONE
        }
        emptyTitle = TextView(this).apply {
            setTextColor(fgColor); textSize = 20f; gravity = Gravity.CENTER
        }
        emptyBody = TextView(this).apply {
            setTextColor(subColor); textSize = 15f; gravity = Gravity.CENTER
            setPadding(0, dp(10), 0, dp(16))
        }
        grantButton = TextView(this).apply {
            text = getString(R.string.grant_permission)
            contentDescription = getString(R.string.grant_permission)
            setTextColor(accentColor)
            textSize = 16f
            gravity = Gravity.CENTER
            minHeight = dp(48)
            setPadding(dp(12), dp(12), dp(12), dp(12))
            setOnClickListener { requestMediaPermission() }
        }
        emptyOpen = TextView(this).apply {
            text = getString(R.string.action_import)
            minHeight = dp(48)
            setTextColor(accentColor)
            textSize = 16f
            gravity = Gravity.CENTER
            setPadding(dp(12), dp(12), dp(12), dp(12))
            setOnClickListener { openPicker() }
        }
        loadingView = android.widget.ProgressBar(this).apply {
            contentDescription = getString(R.string.loading)
            visibility = View.GONE
            // Most libraries are there before anyone sees this.
            alpha = 0f
            animate().alpha(1f).setStartDelay(400L).setDuration(200L).start()
        }
        emptyView.addView(loadingView, LinearLayout.LayoutParams(dp(36), dp(36)))
        emptyView.addView(emptyTitle)
        emptyView.addView(emptyBody)
        emptyView.addView(grantButton)
        emptyView.addView(emptyOpen)
        contentFrame.addView(emptyView)
        blurView = BackdropBlurView(this).apply {
            source = listView
            fillColor = Ui.background(this@GalleryActivity)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, Gravity.TOP,
            )
        }
        contentHost.addView(contentFrame)
        contentHost.addView(blurView)
        contentHost.addView(headerWrapper)
        listView.setOnScrollListener(object : android.widget.AbsListView.OnScrollListener {
            override fun onScrollStateChanged(view: android.widget.AbsListView?, scrollState: Int) {
                // Any drag, in either direction or even at the top, collapses
                // the tab capsule to the compact segment bar once.
                if (scrollState == android.widget.AbsListView.OnScrollListener.SCROLL_STATE_TOUCH_SCROLL) {
                    setBottomCompact(true)
                }
                blurRefresh.run()
            }

            override fun onScroll(
                view: android.widget.AbsListView?,
                firstVisibleItem: Int,
                visibleItemCount: Int,
                totalItemCount: Int,
            ) {
                // onScroll also fires on initial data layout, so collapsing
                // is driven only by real drags (SCROLL_STATE_TOUCH_SCROLL).
                blurRefresh.run()
            }
        })
        // Keep the first row below the header while letting scrolled rows
        // draw beneath the frosted header (clipToPadding is false).
        headerWrapper.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            val top = headerWrapper.height
            // The header is padded for a navigation bar or a camera at the side.
            val sideInsets = intArrayOf(headerWrapper.paddingLeft, headerWrapper.paddingRight)
            if (listView.paddingTop != top || listView.paddingLeft != sideInsets[0] || listView.paddingRight != sideInsets[1]) {
                listView.setPadding(sideInsets[0], top, sideInsets[1], listBottomPad)
                emptyView.setPadding(sideInsets[0] + dp(32), top, sideInsets[1] + dp(32), listBottomPad)
                listView.post { (listView.adapter as? RowAdapter)?.notifyDataSetChanged() }
            }
            val lp = blurView.layoutParams
            if (lp.height != top) {
                lp.height = top
                blurView.layoutParams = lp
                blurView.markDirty()
            }
        }
        root.addView(contentHost)

        // As the tabs that it replaces: share on the left, delete on the right.
        selectionBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(barColor)
            setPadding(dp(8), dp(2), dp(8), dp(2))
            visibility = View.GONE
        }
        selectionCount = TextView(this).apply {
            setTextColor(fgColor)
            Ui.barTextSize(this, 16f)
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            gravity = Gravity.CENTER
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        selectionShare = selectionAction(Glyphs.SHARE, R.string.share) { shareSelected() }
        selectionFavorite = selectionAction(Glyphs.HEART, R.string.favorite_add) { favoriteSelected() }
        selectionRestore = selectionAction(Glyphs.ROTATE_LEFT, R.string.restore) { restoreSelected() }
        selectionBar.addView(selectionShare)
        selectionBar.addView(selectionRestore)
        selectionBar.addView(selectionCount)
        selectionBar.addView(selectionFavorite)
        selectionBar.addView(selectionAction(Glyphs.TRASH, R.string.delete) { confirmDeleteSelected() })
        selectionScroll = FrameLayout(this).apply {
            setBackgroundColor(barColor)
            visibility = View.GONE
            addView(selectionBar)
        }
        // Above the navigation bar, not under it.
        Ui.padForBars(selectionScroll, padBottom = true)
        root.addView(selectionScroll)

        tabBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            background = Ui.frosted(this@GalleryActivity, 26f)
            setPadding(dp(6), dp(5), dp(6), dp(6))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        tabLibrary = tabButton(R.string.tab_library, Glyphs.LIBRARY) { switchTab(Tab.LIBRARY) }
        tabCollections = tabButton(R.string.tab_collections, Glyphs.COLLECTIONS) { switchTab(Tab.COLLECTIONS) }
        tabBar.addView(tabLibrary)
        tabBar.addView(tabCollections)
        // Full state: blurred frosted capsule with Library / Collections tabs.
        tabBlurView = BackdropBlurView(this).apply {
            source = listView
            fillColor = Ui.background(this@GalleryActivity)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0,
            )
            outlineProvider = object : android.view.ViewOutlineProvider() {
                override fun getOutline(view: View, outline: android.graphics.Outline) {
                    outline.setRoundRect(
                        0, 0, view.width, view.height,
                        minOf(dp(26).toFloat(), view.height / 2f),
                    )
                }
            }
            clipToOutline = true
        }
        fullGroup = android.widget.FrameLayout(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            addView(tabBlurView)
            addView(tabBar)
            addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
                val h = tabBar.height
                val lp = tabBlurView.layoutParams
                if (lp.height != h) {
                    lp.height = h
                    tabBlurView.layoutParams = lp
                    tabBlurView.markDirty()
                }
            }
        }
        // Compact state while scrolling: the Library button is its own
        // frosted circle, separate from the Years / Months / All capsule.
        compactLibBlurView = BackdropBlurView(this).apply {
            source = listView
            fillColor = Ui.background(this@GalleryActivity)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            outlineProvider = object : android.view.ViewOutlineProvider() {
                override fun getOutline(view: View, outline: android.graphics.Outline) {
                    outline.setOval(0, 0, view.width, view.height)
                }
            }
            clipToOutline = true
        }
        val compactLibrary = FrameLayout(this).apply {
            contentDescription = getString(R.string.tab_library)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            background = Ui.frosted(this@GalleryActivity, 24f)
            addView(GlyphView(this@GalleryActivity, Glyphs.LIBRARY).apply {
                color = accentColor
                layoutParams = FrameLayout.LayoutParams(dp(22), dp(22), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
            setOnClickListener {
                // Expand to the Library / Collections capsule; the next
                // scroll in either direction collapses it again.
                setBottomCompact(false)
            }
        }
        val compactLibHost = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(dp(48), dp(48))
            addView(compactLibBlurView)
            addView(compactLibrary)
        }
        val segmentCapsule = FrameLayout(this).apply {
            background = Ui.frosted(this@GalleryActivity, 24f)
            setPadding(dp(3), dp(3), dp(3), dp(3))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            addView(segmentRow)
        }
        compactSegBlurView = BackdropBlurView(this).apply {
            source = listView
            fillColor = Ui.background(this@GalleryActivity)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0,
            )
            outlineProvider = object : android.view.ViewOutlineProvider() {
                override fun getOutline(view: View, outline: android.graphics.Outline) {
                    outline.setRoundRect(
                        0, 0, view.width, view.height,
                        minOf(dp(24).toFloat(), view.height / 2f),
                    )
                }
            }
            clipToOutline = true
        }
        val compactSegHost = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f,
            ).apply { marginStart = dp(10) }
            addView(compactSegBlurView)
            addView(segmentCapsule)
            addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
                val h = segmentCapsule.height
                val lp = compactSegBlurView.layoutParams
                if (lp.height != h) {
                    lp.height = h
                    compactSegBlurView.layoutParams = lp
                    compactSegBlurView.markDirty()
                }
            }
        }
        compactRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            visibility = View.INVISIBLE
            addView(compactLibHost)
            addView(compactSegHost)
        }
        // iOS 26: floating blurred glass capsule plus a separate search circle.
        val tabHost = FrameLayout(this).apply {
            addView(fullGroup)
            addView(compactRow)
        }

        val searchHost = FrameLayout(this)
        val searchCircle = FrameLayout(this).apply {
            contentDescription = getString(R.string.tab_search)
            background = Ui.frosted(this@GalleryActivity, 26f)
            addView(GlyphView(this@GalleryActivity, Glyphs.SEARCH).apply {
                color = fgColor
                layoutParams = FrameLayout.LayoutParams(dp(22), dp(22), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
            setOnClickListener { openSearch() }
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }
        searchBlurView = BackdropBlurView(this).apply {
            source = listView
            fillColor = Ui.background(this@GalleryActivity)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
            outlineProvider = object : android.view.ViewOutlineProvider() {
                override fun getOutline(view: View, outline: android.graphics.Outline) {
                    outline.setOval(0, 0, view.width, view.height)
                }
            }
            clipToOutline = true
        }
        searchHost.addView(searchBlurView)
        searchHost.addView(searchCircle)
        val bottomRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            addView(tabHost, LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f,
            ))
            addView(searchHost, LinearLayout.LayoutParams(dp(52), dp(52)).apply {
                marginStart = dp(20)
            })
        }
        tabWrapper = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(4), dp(16), dp(8))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM,
            )
            addView(bottomRow, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ))
        }
        Ui.padForBars(tabWrapper, padBottom = true)

        setContentView(FrameLayout(this).apply {
            addView(root)
            addView(tabWrapper)
        })
        Ui.systemBarIcons(this, isNight)
        if (searchQuery.isNotEmpty()) searchInput.setText(searchQuery)
        updateChrome()
        updateEmptyState()
    }

    /** Glass capsule/button label ("Select"). */
    private fun pillTextButton(label: String, round: Boolean, onClick: () -> Unit): TextView =
        TextView(this).apply {
            text = label
            contentDescription = label
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setTextColor(if (round) fgColor else accentColor)
            gravity = Gravity.CENTER
            minHeight = dp(48)
            minWidth = dp(48)
            maxLines = 1
            Ui.barTextSize(this, 16f)
            setPadding(dp(if (round) 16 else 8), 0, dp(if (round) 16 else 8), 0)
            if (round) {
                background = Ui.frosted(this@GalleryActivity, 24f)
                clipToOutline = true
            } else {
                setBackgroundColor(Color.TRANSPARENT)
            }
            setOnClickListener { onClick() }
        }

    /** Round glass icon button for the header (menu). */
    private fun pillIconButton(glyph: Int, description: String, onClick: () -> Unit): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            contentDescription = description
            minimumWidth = dp(48)
            minimumHeight = dp(48)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            background = Ui.frosted(this@GalleryActivity, 24f)
            addView(GlyphView(this@GalleryActivity, glyph).apply {
                color = fgColor
                layoutParams = LinearLayout.LayoutParams(dp(22), dp(22))
            })
            Ui.pressFeedback(this)
            setOnClickListener { onClick() }
        }

    private fun segmentButton(label: String, onClick: () -> Unit): TextView = TextView(this).apply {
        text = label
        contentDescription = label
        setTextColor(subColor)
        gravity = Gravity.CENTER
        minHeight = dp(42)
        maxLines = 1
        Ui.barTextSize(this, 14f)
        minWidth = 0
        setPadding(dp(6), 0, dp(6), 0)
        setBackgroundColor(Color.TRANSPARENT)
        layoutParams = LinearLayout.LayoutParams(
            0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f,
        )
        setOnClickListener { onClick() }
    }

    /** iOS-style segment switch: crossfade the grid and slide the pill. */
    private fun setSegment(newSegment: Segment) {
        if (segment == newSegment && tab == Tab.LIBRARY) return
        segment = newSegment
        if (tab != Tab.LIBRARY) { rebuildRows(); return }
        if (!switchingSegment) {
            switchingSegment = true
            listView.animate().alpha(0f).setDuration(90).withEndAction {
                rebuildRows()
                listView.animate().alpha(1f).setDuration(180)
                    .setInterpolator(Ui.ease()).withEndAction { switchingSegment = false }.start()
            }.start()
        } else {
            rebuildRows()
        }
        slideSegmentIndicator()
    }

    /** Animates the white pill under the selected segment button. */
    private fun slideSegmentIndicator() {
        if (!::segmentIndicator.isInitialized) return
        val selected = when (segment) {
            Segment.YEARS -> segYears
            Segment.MONTHS -> segMonths
            Segment.ALL -> segAll
        }
        if (selected.width == 0) {
            selected.post { slideSegmentIndicator() }
            return
        }
        val targetX = selected.left.toFloat()
        val targetW = selected.width
        val lp = segmentIndicator.layoutParams as android.widget.FrameLayout.LayoutParams
        val startX = lp.leftMargin.toFloat()
        val startW = lp.width
        if (lp.width == 0) {
            lp.leftMargin = selected.left
            lp.width = targetW
            lp.height = selected.height
            lp.topMargin = selected.top
            segmentIndicator.layoutParams = lp
            return
        }
        android.animation.ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 260
            interpolator = Ui.spring()
            addUpdateListener { animator ->
                val f = animator.animatedValue as Float
                lp.leftMargin = (startX + (targetX - startX) * f).toInt()
                lp.width = (startW + (targetW - startW) * f).toInt()
                segmentIndicator.layoutParams = lp
            }
            start()
        }
    }

    private fun tabButton(labelRes: Int, glyph: Int, onClick: () -> Unit): LinearLayout = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        gravity = Gravity.CENTER
        layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        contentDescription = getString(labelRes)
        val icon = GlyphView(this@GalleryActivity, glyph).apply {
            color = subColor
            layoutParams = LinearLayout.LayoutParams(dp(24), dp(24)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
            }
        }
        val label = TextView(this@GalleryActivity).apply {
            text = getString(labelRes)
            Ui.barTextSize(this, 11f)
            maxLines = 1
            gravity = Gravity.CENTER
            includeFontPadding = false
            setPadding(0, dp(2), 0, 0)
        }
        icon.tag = "icon"
        label.tag = "label"
        addView(icon)
        addView(label)
        Ui.pressFeedback(this)
        setOnClickListener { onClick() }
    }

    private fun selectionAction(glyph: Int, description: Int, onClick: () -> Unit): FrameLayout = FrameLayout(this).apply {
        contentDescription = getString(description)
        tooltipText = contentDescription
        layoutParams = LinearLayout.LayoutParams(dp(56), dp(52))
        addView(GlyphView(this@GalleryActivity, glyph).apply {
            color = accentColor
            layoutParams = FrameLayout.LayoutParams(dp(24), dp(24), Gravity.CENTER)
        })
        Ui.pressFeedback(this)
        setOnClickListener { onClick() }
    }

    private fun dp(value: Int): Int = Ui.dp(this, value)

    /** Back from a drilled-in album: return to the list it came from. */
    private fun closeAlbumFilter() {
        albumKind = null
        filterYear = null
        filterMonth = null
        rebuildRows()
    }

    private val backGate = BackGate(this) { goBack() }

    private fun canGoBack(): Boolean =
        selectionMode || tab == Tab.SEARCH || albumKind != null || filterYear != null || filterMonth != null

    @Deprecated("Called before API 33 only; see backGate")
    override fun onBackPressed() {
        @Suppress("DEPRECATION")
        if (canGoBack()) goBack() else super.onBackPressed()
    }

    private fun goBack() {
        when {
            selectionMode -> exitSelection()
            tab == Tab.SEARCH -> closeSearch()
            else -> closeAlbumFilter()
        }
    }

    private fun switchTab(newTab: Tab) {
        if (tab == newTab) {
            // Tapping the active Collections tab pops a drilled-in album.
            if (newTab == Tab.COLLECTIONS && albumKind != null) closeAlbumFilter()
            return
        }
        // Filters belong to the screen they were opened from.
        if (albumKind != null) { albumKind = null; filterYear = null; filterMonth = null }
        if (tab == Tab.SEARCH && newTab != Tab.SEARCH) {
            // Leaving search clears the query, like iOS.
            searchOpen = false
            searchInput.setText("")
            searchQuery = ""
        }
        tab = newTab
        if (tab == Tab.COLLECTIONS) exitSelectionQuiet()
        // iOS crossfades between the Library and Collections screens.
        listView.animate().alpha(0f).setDuration(90).withEndAction {
            rebuildRows()
            listView.animate().alpha(1f).setDuration(180).setInterpolator(Ui.ease()).start()
        }.start()
    }

    /** iOS 27: search lives at the top of Library as a field that slides in. */
    private fun openSearch() {
        if (tab == Tab.SEARCH && searchBar.visibility == View.VISIBLE) return
        tab = Tab.SEARCH
        searchOpen = true
        searchBar.visibility = View.VISIBLE
        searchBar.alpha = 0f
        searchBar.translationY = -dp(12).toFloat()
        searchBar.animate().alpha(1f).translationY(0f).setDuration(220)
            .setInterpolator(Ui.ease()).start()
        searchInput.requestFocus()
        rebuildRows()
    }

    private fun closeSearch() {
        searchOpen = false
        searchBar.animate().alpha(0f).translationY(-dp(12).toFloat()).setDuration(160)
            .withEndAction { searchBar.visibility = View.GONE }.start()
        searchInput.setText("")
        searchQuery = ""
        tab = Tab.LIBRARY
        rebuildRows()
    }

    // ------------------------------------------------------------------
    // Data loading

    private fun mediaPermissions(): Array<String> =
        if (Build.VERSION.SDK_INT >= 34) {
            arrayOf(
                Manifest.permission.READ_MEDIA_IMAGES,
                Manifest.permission.READ_MEDIA_VIDEO,
                Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED,
            )
        } else if (Build.VERSION.SDK_INT >= 33) {
            arrayOf(Manifest.permission.READ_MEDIA_IMAGES, Manifest.permission.READ_MEDIA_VIDEO)
        } else {
            arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
        }

    private fun hasMediaPermission(): Boolean =
        mediaPermissions().any { checkSelfPermission(it) == PackageManager.PERMISSION_GRANTED }

    /** Only the settings of the system can still give access. */
    private var askInSettings = false

    /** Android 14: the user has chosen some photos, and the app sees only these. */
    private fun hasPartialAccess(): Boolean = Build.VERSION.SDK_INT >= 34 &&
        checkSelfPermission(Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED) == PackageManager.PERMISSION_GRANTED &&
        checkSelfPermission(Manifest.permission.READ_MEDIA_IMAGES) != PackageManager.PERMISSION_GRANTED

    private fun openAppSettings() {
        val app = Uri.fromParts("package", packageName, null)
        runCatching { startActivity(Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS, app)) }
    }

    private fun requestMediaPermission() {
        if (askInSettings) {
            openAppSettings()
            return
        }
        try {
            requestPermissions(mediaPermissions(), REQUEST_MEDIA_PERMISSION)
        } catch (_: Exception) {
            // Some platforms reject the "user selected" pseudo permission
            // when full access is already decided; retry with the base one.
            runCatching {
                requestPermissions(arrayOf(Manifest.permission.READ_MEDIA_IMAGES), REQUEST_MEDIA_PERMISSION)
            }
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_MEDIA_PERMISSION) {
            // After two refusals the system does not ask any more.
            askInSettings = !hasMediaPermission() && !shouldShowRequestPermissionRationale(mediaPermissions().first())
            reloadItems()
        }
        if (requestCode == REQUEST_WRITE_STORAGE) {
            val uris = deleteAfterPermission
            deleteAfterPermission = emptyList()
            if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) deleteDirectly(uris)
        }
    }

    private fun reloadItems() {
        if (!::listView.isInitialized) return
        val gen = ++reloadGeneration
        val granted = hasMediaPermission()
        libraryStale = false
        loadedWithPermission = granted
        fun show(items: List<PhotoItem>, trashed: List<PhotoItem>?, favs: Set<String>) = runOnUiThread {
            if (gen != reloadGeneration || isDestroyed) return@runOnUiThread
            // Most reloads find nothing new; the grid then stays as it is.
            if (loadedOnce && items == allItems && favs == favorites && (trashed == null || trashed == trashedItems)) {
                updateEmptyState()
                return@runOnUiThread
            }
            loadedOnce = true
            allItems = items
            trashed?.let { trashedItems = it }
            favorites = favs
            rebuildRows()
            if (restoredPosition > 0 && rows.isNotEmpty()) {
                listView.setSelection(restoredPosition.coerceAtMost(rows.lastIndex))
                restoredPosition = 0
            }
        }
        try {
            loadExecutor.execute {
                val favs = repository.favoriteUris()
                val first = allItems.isEmpty()
                val loaded = try {
                    repository.loadItems(granted) { if (first) show(it, null, favs) }
                } catch (_: Exception) {
                    // Keep what is shown, and try again the next time.
                    libraryStale = true
                    return@execute
                }
                show(loaded, repository.loadTrashed(granted), favs)
            }
        } catch (_: RejectedExecutionException) {
            // Activity destroyed; the next resume reloads.
        }
    }

    private fun showOverflowMenu() {
        val options = arrayOf(
            getString(R.string.action_import),
            getString(R.string.action_columns_reset),
        )
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.tab_library))
            .setItems(options) { _, which ->
                when (which) {
                    0 -> openPicker()
                    1 -> {
                        cols = columns.usual
                        applyGridDensity()
                    }
                }
            }
            .setNegativeButton(getString(R.string.close), null)
            .show()
    }

    // ------------------------------------------------------------------
    // Row building

    private fun albumTitle(kind: AlbumKind): String = getString(
        when (kind) {
            AlbumKind.FAVORITES -> R.string.album_favorites
            AlbumKind.RECENTS -> R.string.album_recents
            AlbumKind.SAVED -> R.string.album_saved
            AlbumKind.SCREENSHOTS -> R.string.album_screenshots
            AlbumKind.ALL -> R.string.collection_all_photos
            AlbumKind.CAPTURED -> R.string.collection_captured
            AlbumKind.SHARED -> R.string.collection_shared_folders
            AlbumKind.MEDIA_PHOTOS -> R.string.media_photos
            AlbumKind.MEDIA_VIDEOS -> R.string.media_videos
            AlbumKind.MEDIA_GIFS -> R.string.media_gifs
            AlbumKind.FOLDER -> R.string.section_folders
            AlbumKind.DELETED -> R.string.album_deleted
        },
    )

    private fun currentAlbumTitle(): String = when (val kind = albumKind) {
        null -> ""
        AlbumKind.FOLDER -> albumFolder.orEmpty()
        else -> albumTitle(kind)
    }

    private fun openAlbum(kind: AlbumKind, folder: String?) {
        albumKind = kind
        albumFolder = folder
        filterYear = null; filterMonth = null
        segment = Segment.ALL
        rebuildRows()
        listView.post { listView.setSelection(0) }
    }

    private fun photoCountLabel(count: Int): String =
        resources.getQuantityString(R.plurals.item_count, count, count)

    private fun recentUriSet(): Set<String> = repository.recentUris().map { it.toString() }.toSet()

    private fun albumMatches(kind: AlbumKind, item: PhotoItem, recents: Set<String>): Boolean = when (kind) {
        AlbumKind.FAVORITES -> item.uri.toString() in favorites
        AlbumKind.RECENTS -> item.dateMs >= System.currentTimeMillis() - RECENTS_WINDOW_MS || item.uri.toString() in recents
        AlbumKind.SAVED -> item.bucket.equals("OpenCodecs", ignoreCase = true) ||
            item.relativePath.contains("OpenCodecs", ignoreCase = true) ||
            (item.uri.path?.contains("OpenCodecs") == true)
        AlbumKind.SCREENSHOTS -> item.bucket.equals("Screenshots", ignoreCase = true) ||
            item.relativePath.contains("Screenshots", ignoreCase = true) ||
            (item.uri.path?.contains("Screenshots") == true) ||
            item.name.startsWith("Screenshot", ignoreCase = true)
        AlbumKind.ALL -> true
        AlbumKind.CAPTURED -> item.bucket.equals("Camera", ignoreCase = true) ||
            item.relativePath.contains("DCIM/Camera", ignoreCase = true)
        AlbumKind.SHARED -> !item.fromMediaStore
        AlbumKind.MEDIA_PHOTOS -> !item.isVideo && !item.isGif
        AlbumKind.MEDIA_VIDEOS -> item.isVideo
        AlbumKind.MEDIA_GIFS -> item.isGif
        AlbumKind.FOLDER -> item.bucket == albumFolder
        AlbumKind.DELETED -> false
    }

    /** The items of the open album, or those that the search finds. */
    private fun filteredBase(): List<PhotoItem> {
        if (albumKind == AlbumKind.DELETED) return trashedItems
        var list = allItems
        albumKind?.let { kind ->
            val recents = recentUriSet()
            list = list.filter { albumMatches(kind, it, recents) }
        }
        if (tab == Tab.SEARCH && searchQuery.isNotBlank()) {
            val search = LibrarySearch(searchQuery)
            list = list.filter {
                search.matches(
                    SearchFacts(it.name, it.bucket, it.mime, it.dateMs, it.uri.toString() in favorites),
                )
            }
        }
        return list
    }

    /** What the grid shows, with the year or month that was tapped. */
    private fun shownItems(): List<PhotoItem> {
        val base = filteredBase()
        val months = MonthIndex()
        val (year, month) = filterYear to filterMonth
        return when {
            month != null -> base.filter { months.of(it.dateMs) == month }
            year != null -> base.filter { months.of(it.dateMs) / 12 == year }
            else -> base
        }
    }

    private fun monthLabel(index: Int): String {
        val calendar = java.util.GregorianCalendar(index / 12, index % 12, 1)
        return monthLabelOf(calendar.timeInMillis)
    }

    /**
     * Applies a new [cols] density immediately: re-chunks the rows and
     * re-binds the visible photo rows so every tile resizes in place.
     * (`rebuildRows` alone only re-chunks the data; recycled row views
     * kept their old cell count/height until the row was scrolled away
     * or the tab was rebuilt, which made pinch appear to zoom only a few
     * tiles.)  Keeps the first visible photo anchored on screen.
     */
    private fun applyGridDensity() {
        if (!::listView.isInitialized) return
        val anchor = visibleAnchor()
        rebuildRows()
        if (anchor != null) {
            val rowIndex = rows.indexOfFirst { row ->
                row is Row.PhotoRow && row.items.any { it.uri == anchor.first }
            }
            if (rowIndex >= 0) listView.setSelectionFromTop(rowIndex, anchor.second)
        }
        listView.requestLayout()
    }

    /** First visible photo row's first item URI and the row's top offset. */
    private fun visibleAnchor(): Pair<Uri, Int>? {
        val first = listView.firstVisiblePosition
        val last = rows.size.coerceAtMost(first + 4)
        for (index in first until last) {
            val row = rows.getOrNull(index) ?: break
            if (row is Row.PhotoRow) {
                val child = listView.getChildAt(index - first) ?: continue
                val item = row.items.firstOrNull() ?: continue
                return item.uri to child.top
            }
        }
        return null
    }

    private fun rebuildRows() {
        if (!::listView.isInitialized) return
        val built = mutableListOf<Row>()
        currentList = emptyList()
        when (tab) {
            Tab.COLLECTIONS, Tab.LIBRARY, Tab.SEARCH -> {
                if (tab == Tab.COLLECTIONS && albumKind == null) {
                    val recents = recentUriSet()
                    fun itemsOf(kind: AlbumKind) = allItems.filter { albumMatches(kind, it, recents) }
                    // iOS 27 Collections: an Albums grid, Media Types, then
                    // Utilities.  Empty collections are omitted entirely, and a
                    // section header only appears when its section has rows.
                    val albumKinds = listOf(
                        AlbumKind.FAVORITES, AlbumKind.RECENTS, AlbumKind.SCREENSHOTS,
                        AlbumKind.SAVED, AlbumKind.SHARED,
                    )
                    val albumCards = albumKinds.mapNotNull { kind ->
                        val items = itemsOf(kind)
                        if (items.isEmpty()) null
                        else AlbumCard(kind, albumTitle(kind), items.size, items.firstOrNull())
                    }
                    if (albumCards.isNotEmpty()) {
                        built.add(Row.SectionHeader(getString(R.string.section_albums)))
                        built.addAll(albumCards.chunked(columns.albums).map { Row.AlbumCards(it) })
                    }
                    val mediaKinds = listOf(
                        AlbumKind.MEDIA_PHOTOS, AlbumKind.MEDIA_VIDEOS, AlbumKind.MEDIA_GIFS,
                    )
                    val mediaCards = mediaKinds.mapNotNull { kind ->
                        val items = itemsOf(kind)
                        if (items.isEmpty()) null
                        else AlbumCard(kind, albumTitle(kind), items.size, items.firstOrNull())
                    }
                    if (mediaCards.isNotEmpty()) {
                        built.add(Row.SectionHeader(getString(R.string.section_media_types)))
                        built.addAll(mediaCards.chunked(columns.albums).map { Row.AlbumCards(it) })
                    }
                    val special = setOf("camera", "screenshots", "opencodecs", "")
                    val folders = allItems.groupBy { it.bucket }
                        .filterKeys { it.lowercase() !in special }
                        .map { (name, items) ->
                            AlbumCard(AlbumKind.FOLDER, name, items.size, items.first(), name)
                        }
                        .sortedByDescending { it.count }
                    if (folders.isNotEmpty()) {
                        built.add(Row.SectionHeader(getString(R.string.section_folders)))
                        built.addAll(folders.chunked(columns.albums).map { Row.AlbumCards(it) })
                    }
                    val utilities = listOf(
                        Utility(getString(R.string.collection_all_photos), allItems.size, Glyphs.LIBRARY, AlbumKind.ALL),
                        Utility(getString(R.string.collection_captured), itemsOf(AlbumKind.CAPTURED).size, Glyphs.CAMERA, AlbumKind.CAPTURED),
                        Utility(getString(R.string.collection_shared_folders), itemsOf(AlbumKind.SHARED).size, Glyphs.FOLDER, AlbumKind.SHARED),
                        Utility(getString(R.string.album_deleted), trashedItems.size, Glyphs.TRASH, AlbumKind.DELETED),
                    ).filter { it.count > 0 }
                    if (utilities.isNotEmpty()) {
                        built.add(Row.SectionHeader(getString(R.string.section_utilities)))
                        utilities.forEach { built.add(Row.UtilityRow(it)) }
                    }
                } else {
                    // A tapped collection drills in without leaving its
                    // tab: the Collections list becomes the album's grid.
                    val items = shownItems()
                    val months = MonthIndex()
                    when (segment) {
                        Segment.YEARS -> {
                            for (year in sectionsOf(items.size) { months.of(items[it].dateMs) / 12 }) {
                                val tile = Tile(
                                    year.key.toString(), photoCountLabel(year.size), items[year.from], year.key, null,
                                )
                                built.add(Row.TileRow(tile))
                            }
                        }
                        Segment.MONTHS -> {
                            for (month in sectionsOf(items.size) { months.of(items[it].dateMs) }) {
                                val tile = Tile(
                                    monthLabel(month.key), photoCountLabel(month.size), items[month.from], null, month.key,
                                )
                                built.add(Row.TileRow(tile))
                            }
                        }
                        Segment.ALL -> {
                            currentList = items
                            for (month in sectionsOf(items.size) { months.of(items[it].dateMs) }) {
                                built.add(Row.Header(monthLabel(month.key)))
                                for (from in month.from until month.to step cols) {
                                    val to = minOf(from + cols, month.to)
                                    built.add(Row.PhotoRow(items.subList(from, to), from))
                                }
                            }
                        }
                    }
                }
            }
        }
        rows = built
        (listView.adapter as? RowAdapter)?.notifyDataSetChanged()
        updateChrome()
        updateEmptyState()
        if (::blurView.isInitialized) {
            mainHandler.removeCallbacks(blurRefresh)
            mainHandler.post(blurRefresh)
        }
    }

    /** Compact segment bar is only meaningful on the plain Library grid. */
    private fun canCompactBottomBar(): Boolean =
        tab == Tab.LIBRARY && albumKind == null && !selectionMode

    /**
     * iPhone Photos bottom-bar morph: full Library / Collections tabs by
     * default, collapsing on any scroll to a separate circular Library
     * button plus the Years / Months / All capsule. Tapping the Library
     * button expands the tabs again until the next scroll.
     */
    private fun setBottomCompact(compact: Boolean) {
        if (!::fullGroup.isInitialized || !::compactRow.isInitialized) return
        val target = compact && canCompactBottomBar()
        if (target == bottomCompact) return
        bottomCompact = target
        val incoming: View = if (target) compactRow else fullGroup
        val outgoing: View = if (target) fullGroup else compactRow
        outgoing.animate().cancel()
        incoming.animate().cancel()
        // Crossfade with a slight lift/scale so state changes feel continuous.
        outgoing.animate()
            .alpha(0f)
            .scaleX(0.94f).scaleY(0.94f)
            .setDuration(130L)
            .setInterpolator(Ui.ease())
            .withEndAction {
                if (bottomCompact == target) {
                    outgoing.visibility = View.INVISIBLE
                    outgoing.alpha = 1f
                    outgoing.scaleX = 1f
                    outgoing.scaleY = 1f
                }
            }.start()
        incoming.visibility = View.VISIBLE
        incoming.alpha = 0f
        incoming.scaleX = 0.94f
        incoming.scaleY = 0.94f
        blurRefresh.run()
        incoming.animate()
            .alpha(1f)
            .scaleX(1f).scaleY(1f)
            .setStartDelay(45L)
            .setDuration(240L)
            .setInterpolator(Ui.spring())
            .start()
    }

    /** Keeps non-Library screens (Collections, albums, selection) expanded. */
    private fun updateBottomBar() {
        if (!canCompactBottomBar()) setBottomCompact(false)
    }

    /** Search text changes debounce; plain rebuilds (segment taps) are immediate. */
    private val searchRebuild = Runnable {
        if (tab == Tab.SEARCH) rebuildRows()
    }

    private fun scheduleSearchRebuild() {
        if (!::listView.isInitialized) return
        mainHandler.removeCallbacks(searchRebuild)
        mainHandler.postDelayed(searchRebuild, 220L)
    }

    private fun updateChrome() {
        if (!::titleView.isInitialized) return
        val drilled = albumKind != null
        titleView.text = when {
            drilled -> currentAlbumTitle()
            tab == Tab.COLLECTIONS -> getString(R.string.tab_collections)
            tab == Tab.SEARCH -> getString(R.string.tab_search)
            else -> getString(R.string.tab_library)
        }
        titleBack.visibility = if (drilled) View.VISIBLE else View.GONE
        // A drilled-in album shows its grid; the segment pill belongs to
        // the plain Library.
        segmentRow.visibility =
            if (tab != Tab.COLLECTIONS && !drilled) View.VISIBLE else View.GONE
        searchBar.visibility = if (tab == Tab.SEARCH) View.VISIBLE else View.GONE
        val grid = segment == Segment.ALL && (tab != Tab.COLLECTIONS || drilled)
        selectButton.visibility = if (selectionMode || !grid || currentList.isEmpty()) View.GONE else View.VISIBLE
        menuButton.visibility = if (selectionMode) View.GONE else View.VISIBLE
        selectAllButton.visibility = if (selectionMode) View.VISIBLE else View.GONE
        cancelButton.visibility = selectAllButton.visibility
        // The buttons need the room for large text.
        titleView.visibility = if (selectionMode) View.INVISIBLE else View.VISIBLE
        backGate.enabled = canGoBack()
        updateBottomBar()
        if (::segYears.isInitialized) {
            val pairs = listOf(segYears to Segment.YEARS, segMonths to Segment.MONTHS, segAll to Segment.ALL)
            val idleSegment = if (isNight) 0xCCFFFFFF.toInt() else 0x99000000.toInt()
            for ((button, seg) in pairs) {
                val selected = segment == seg && tab == Tab.LIBRARY && !drilled
                button.setTextColor(if (selected) Ui.text(this) else idleSegment)
                button.typeface = if (selected) {
                    android.graphics.Typeface.DEFAULT_BOLD
                } else {
                    android.graphics.Typeface.DEFAULT
                }
            }
            if (tab == Tab.LIBRARY && !drilled) slideSegmentIndicator()
        }
        if (::tabLibrary.isInitialized) {
            for ((button, t) in listOf(tabLibrary to Tab.LIBRARY, tabCollections to Tab.COLLECTIONS)) {
                val icon = button.findViewWithTag<GlyphView>("icon")
                val label = button.findViewWithTag<TextView>("label")
                val selected = tab == t || (t == Tab.LIBRARY && tab == Tab.SEARCH)
                val color = if (selected) accentColor else if (isNight) 0xE6FFFFFF.toInt() else subColor
                icon.color = color
                icon.filled = selected
                label.setTextColor(color)
                // iOS springs the active glyph slightly larger.
                val target = if (selected) 1.12f else 1f
                if (icon.scaleX != target) {
                    icon.animate().scaleX(target).scaleY(target).setDuration(220)
                        .setInterpolator(Ui.spring()).start()
                }
            }
        }
        val filterText = buildString {
            val month = filterMonth
            val year = filterYear
            if (month != null) append(monthLabel(month)) else if (year != null) append(year)
        }
        if (::accessBar.isInitialized) {
            val partial = tab != Tab.SEARCH && !drilled && !selectionMode && hasPartialAccess()
            accessBar.visibility = if (partial) View.VISIBLE else View.GONE
        }
        if (::albumBar.isInitialized) {
            albumBar.visibility = if (filterText.isNotBlank()) View.VISIBLE else View.GONE
            albumBarText.text = filterText
        }
        if (::selectionBar.isInitialized) {
            selectionBar.visibility = if (selectionMode) View.VISIBLE else View.GONE
            selectionScroll.visibility = selectionBar.visibility
            val deleted = albumKind == AlbumKind.DELETED
            selectionFavorite.visibility = if (deleted) View.GONE else View.VISIBLE
            selectionShare.visibility = selectionFavorite.visibility
            selectionRestore.visibility = if (deleted) View.VISIBLE else View.GONE
            // Selection actions replace the tab bar while active (iOS).
            if (::tabWrapper.isInitialized) {
                tabWrapper.visibility = if (selectionMode) View.GONE else View.VISIBLE
            }
            updateSelectionCount()
        }
    }

    private fun updateEmptyState() {
        val hasRows = rows.any { it !is Row.Header }
        val searching = tab == Tab.SEARCH && searchQuery.isNotBlank()
        if (hasRows) {
            emptyView.visibility = View.GONE
            listView.visibility = View.VISIBLE
        } else {
            listView.visibility = View.GONE
            emptyView.visibility = View.VISIBLE
            val blocked = !hasMediaPermission() && allItems.isEmpty()
            val (title, body) = when {
                !loadedOnce -> 0 to 0
                searching -> R.string.no_search_results to R.string.no_search_results_body
                blocked -> R.string.media_permission_title to
                    if (askInSettings) R.string.media_permission_settings else R.string.media_permission_body
                albumKind == AlbumKind.DELETED -> R.string.empty_deleted_title to R.string.empty_deleted_body
                albumKind != null -> R.string.empty_album_title to 0
                else -> R.string.empty_library_title to R.string.empty_library_body
            }
            emptyTitle.text = if (title == 0) "" else getString(title)
            emptyBody.text = if (body == 0) "" else getString(body)
            loadingView.visibility = if (loadedOnce) View.GONE else View.VISIBLE
            grantButton.visibility = if (blocked && loadedOnce) View.VISIBLE else View.GONE
            grantButton.text = getString(if (askInSettings) R.string.open_settings else R.string.grant_permission)
            grantButton.contentDescription = grantButton.text
            emptyOpen.visibility = if (loadedOnce && !searching && albumKind == null) View.VISIBLE else View.GONE
        }
    }

    // ------------------------------------------------------------------
    // Adapter

    private inner class RowAdapter : BaseAdapter() {
        override fun getCount(): Int = rows.size
        override fun getItem(position: Int): Row = rows[position]
        override fun getItemId(position: Int): Long = position.toLong()

        // Each kind of row is recycled for itself; as one kind, the rows of
        // photos around a header would be built anew while scrolling.
        override fun getViewTypeCount(): Int = 6
        override fun getItemViewType(position: Int): Int = when (rows[position]) {
            is Row.Header -> 0
            is Row.PhotoRow -> 1
            is Row.TileRow -> 2
            is Row.AlbumCards -> 3
            is Row.UtilityRow -> 4
            is Row.SectionHeader -> 5
        }

        override fun getView(position: Int, convertView: View?, parent: ViewGroup?): View {
            return when (val row = rows[position]) {
                is Row.Header -> headerView(row, convertView)
                is Row.PhotoRow -> photoRowView(row, convertView)
                is Row.TileRow -> tileRowView(row, convertView)
                is Row.AlbumCards -> albumCardsView(row, convertView)
                is Row.UtilityRow -> utilityRowView(row, convertView)
                is Row.SectionHeader -> sectionHeaderView(row, convertView)
            }
        }

        private fun sectionHeaderView(row: Row.SectionHeader, convertView: View?): View {
            val view = (convertView as? TextView)?.takeIf { it.tag == "section" }
                ?: TextView(this@GalleryActivity).apply {
                    tag = "section"
                    setTextColor(fgColor)
                    textSize = 22f
                    setTypeface(typeface, android.graphics.Typeface.BOLD)
                    setPadding(dp(16), dp(18), dp(16), dp(8))
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    )
                }
            view.text = row.text
            markHeading(view)
            return view
        }

        /** Screen readers can go from month to month. */
        private fun markHeading(view: View) {
            if (Build.VERSION.SDK_INT >= 28) view.isAccessibilityHeading = true
        }

        private fun utilityRowView(row: Row.UtilityRow, convertView: View?): View {
            val utility = row.utility
            // Utilities are a handful of rows; building fresh keeps the
            // glyph binding trivial (no recycling state to untangle).
            val rowView = LinearLayout(this@GalleryActivity).apply {
                tag = "utility"
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(20), dp(12), dp(16), dp(12))
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                )
                addView(GlyphView(this@GalleryActivity, utility.glyph).apply {
                    color = accentColor
                    layoutParams = LinearLayout.LayoutParams(dp(24), dp(24)).apply {
                        marginEnd = dp(14)
                    }
                })
                addView(TextView(this@GalleryActivity).apply {
                    tag = "title"
                    setTextColor(fgColor)
                    textSize = 16f
                    text = utility.title
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                })
                addView(TextView(this@GalleryActivity).apply {
                    tag = "count"
                    setTextColor(subColor)
                    textSize = 15f
                    setPadding(0, 0, dp(8), 0)
                    text = photoCountLabel(utility.count)
                })
                addView(GlyphView(this@GalleryActivity, Glyphs.CHEVRON_RIGHT).apply {
                    color = subColor
                    layoutParams = LinearLayout.LayoutParams(dp(16), dp(16))
                })
                contentDescription = "${utility.title}, ${photoCountLabel(utility.count)}"
                setOnClickListener {
                    utility.kind?.let { openAlbum(it, null) }
                }
            }
            return rowView
        }

        private fun headerView(row: Row.Header, convertView: View?): View {
            val view = (convertView as? TextView)?.takeIf { it.tag == "header" }
                ?: TextView(this@GalleryActivity).apply {
                    tag = "header"
                    setTextColor(fgColor)
                    textSize = 16f
                    setTypeface(typeface, android.graphics.Typeface.BOLD)
                    setPadding(dp(16), dp(16), dp(16), dp(6))
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    )
                }
            view.text = row.text
            markHeading(view)
            return view
        }

        private fun photoRowView(row: Row.PhotoRow, convertView: View?): View {
            val rowView = (convertView as? LinearLayout)?.takeIf { it.tag == "photo" }
                ?: LinearLayout(this@GalleryActivity).apply {
                    tag = "photo"
                    orientation = LinearLayout.HORIZONTAL
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    )
                }
            val width = listView.width.takeIf { it > 0 } ?: resources.displayMetrics.widthPixels
            val cellPx = ((width - listView.paddingLeft - listView.paddingRight) / cols).coerceAtLeast(dp(40))
            // A recycled row may still carry cells from the previous column
            // count (e.g. after a pinch); rebuild or resize them so the
            // whole row matches the current density.
            if (rowView.childCount != cols) {
                rowView.removeAllViews()
                repeat(cols) { rowView.addView(newPhotoCell(cellPx)) }
            } else {
                for (i in 0 until cols) {
                    val child = rowView.getChildAt(i)
                    val params = child.layoutParams as LinearLayout.LayoutParams
                    if (params.width != 0 || params.height != cellPx || params.weight != 1f) {
                        params.width = 0
                        params.height = cellPx
                        params.weight = 1f
                        child.layoutParams = params
                    }
                }
            }
            for (i in 0 until cols) {
                val cell = rowView.getChildAt(i) as FrameLayout
                val item = row.items.getOrNull(i)
                bindPhotoCell(cell, item, cellPx)
            }
            return rowView
        }

        private fun newPhotoCell(cellPx: Int): FrameLayout {
            val gap = Ui.gridGap(this@GalleryActivity)
            val cell = FrameLayout(this@GalleryActivity).apply {
                layoutParams = LinearLayout.LayoutParams(0, cellPx, 1f).apply {
                    // Same gap horizontally and vertically between cells.
                    marginStart = gap / 2; marginEnd = gap / 2
                    topMargin = gap / 2; bottomMargin = gap / 2
                }
                setBackgroundColor(placeholderColor)
                clipToOutline = true
                isFocusable = true
            }
            cell.addView(ImageView(this@GalleryActivity).apply {
                tag = "image"
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
                layoutParams = FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
                )
                scaleType = ImageView.ScaleType.CENTER_CROP
            })
            cell.addView(GlyphView(this@GalleryActivity, Glyphs.HEART).apply {
                tag = "fav"
                color = Color.WHITE
                filled = true
                shadow = true
                layoutParams = FrameLayout.LayoutParams(dp(18), dp(18), Gravity.TOP or Gravity.START)
                    .apply { topMargin = dp(5); marginStart = dp(5) }
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
            })
            cell.addView(GlyphView(this@GalleryActivity, Glyphs.MOTION).apply {
                tag = "motion"
                color = Color.WHITE
                shadow = true
                layoutParams = FrameLayout.LayoutParams(dp(18), dp(18), Gravity.TOP or Gravity.END)
                    .apply { topMargin = dp(5); marginEnd = dp(5) }
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
            })
            // Bottom-right badge marks video rows: play glyph + length
            // ("0:28"), so a video is recognizable at a glance (iOS style).
            cell.addView(LinearLayout(this@GalleryActivity).apply {
                tag = "video"
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(4), dp(1), dp(5), dp(1))
                background = Ui.rounded(this@GalleryActivity, 0x99000000.toInt(), 7f)
                layoutParams = FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    Gravity.BOTTOM or Gravity.END,
                ).apply { bottomMargin = dp(5); marginEnd = dp(5) }
                visibility = View.GONE
                addView(GlyphView(this@GalleryActivity, Glyphs.PLAY).apply {
                    tag = "play"
                    color = Color.WHITE
                    layoutParams = LinearLayout.LayoutParams(dp(10), dp(10))
                })
                addView(TextView(this@GalleryActivity).apply {
                    tag = "duration"
                    setTextColor(Color.WHITE)
                    Ui.barTextSize(this, 11f)
                    includeFontPadding = false
                    setPadding(dp(3), 0, 0, 0)
                })
            })
            cell.addView(FrameLayout(this@GalleryActivity).apply {
                tag = "check"
                layoutParams = FrameLayout.LayoutParams(dp(22), dp(22), Gravity.BOTTOM or Gravity.END)
                    .apply { bottomMargin = dp(5); marginEnd = dp(5) }
                background = Ui.rounded(this@GalleryActivity, accentColor, 11f)
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
                addView(GlyphView(this@GalleryActivity, Glyphs.CHECK).apply {
                    color = Color.WHITE
                    layoutParams = FrameLayout.LayoutParams(dp(12), dp(12), Gravity.CENTER)
                })
            })
            return cell
        }

        /**
         * Shows the video badge with the clip's length. MediaStore rows
         * carry DURATION; unindexed files are measured once on the
         * loader thread and cached in [durationCache].
         */
        private fun bindVideoBadge(cell: FrameLayout, item: PhotoItem) {
            val badge = cell.findViewWithTag<LinearLayout>("video") ?: return
            // The default tag finds the badge, so what it shows is noted elsewhere.
            val key = item.uri.toString()
            badge.setTag(R.id.thumb_key, key)
            val expires = item.expiresMs > 0
            // The selection check occupies the same corner; one or the other.
            if ((!item.isVideo && !expires) || (selectionMode && key in selectedUris)) {
                badge.visibility = View.GONE
                return
            }
            badge.visibility = View.VISIBLE
            badge.findViewWithTag<View>("play")?.visibility = if (expires) View.GONE else View.VISIBLE
            val label = badge.findViewWithTag<TextView>("duration") ?: return
            if (expires) {
                val days = daysLeft(item.expiresMs, System.currentTimeMillis())
                label.text = resources.getQuantityString(R.plurals.days_left, days, days)
                return
            }
            val known = item.durationMs.takeIf { it > 0 } ?: durationCache[key]
            if (known != null) {
                label.text = durationLabelOf(known)
                return
            }
            label.text = ""
            val uri = item.uri
            runCatching {
                loadExecutor.execute {
                    // The cell may have been recycled while this waited.
                    if (badge.getTag(R.id.thumb_key) != key || durationCache.containsKey(key)) return@execute
                    val ms = ImageDecoder.videoDurationMs(applicationContext, uri)
                    durationCache[key] = ms
                    runOnUiThread {
                        if (badge.getTag(R.id.thumb_key) == key) label.text = durationLabelOf(ms)
                    }
                }
            }
        }

        private fun bindMotionBadge(cell: FrameLayout, item: PhotoItem) {
            val badge = cell.findViewWithTag<View>("motion")
            val known = MotionPhotos.isKnown(item)
            badge.visibility = if (known == true) View.VISIBLE else View.GONE
            if (known != null) return
            val shown = { cell.getTag(R.id.cell_item) === item }
            MotionPhotos.look(applicationContext, item, shown) {
                if (!shown()) return@look
                badge.visibility = View.VISIBLE
                cell.contentDescription = describe(item, item.uri.toString() in favorites)
            }
        }

        private fun bindPhotoCell(cell: FrameLayout, item: PhotoItem?, cellPx: Int) {
            val image = cell.findViewWithTag<ImageView>("image")
            cell.setTag(R.id.cell_item, item)
            cell.animate().cancel()
            if (item == null) {
                thumbLoader.clear(image)
                cell.visibility = View.INVISIBLE
                return
            }
            cell.visibility = View.VISIBLE
            thumbLoader.into(image, item, cellPx)
            cell.findViewWithTag<View>("fav").visibility =
                if (item.uri.toString() in favorites) View.VISIBLE else View.GONE
            bindSelection(cell, item, animate = false)
            bindMotionBadge(cell, item)
            cell.setOnClickListener {
                when {
                    selectionMode -> toggleSelect(item)
                    // What is deleted can only be restored or removed.
                    albumKind == AlbumKind.DELETED -> enterSelection(item)
                    else -> openPhoto(item, cell)
                }
            }
            cell.setOnLongClickListener {
                // A pinch can also trip ListView's long press; only enter
                // selection on a real single-finger press.
                if (!selectionMode && !pinchDetector.isInProgress && !multiTouchActive) enterSelection(item)
                true
            }
        }

        /** iOS checkmark selection: dim + scale the tile while selected. */
        fun bindSelection(cell: FrameLayout, item: PhotoItem, animate: Boolean) {
            val key = item.uri.toString()
            val selected = selectionMode && key in selectedUris
            val alpha = if (selected) 0.7f else 1f
            val scale = if (selected) 0.92f else 1f
            if (!animate) {
                cell.alpha = alpha
                cell.scaleX = scale
                cell.scaleY = scale
            } else if (cell.isSelected != selected) {
                cell.animate().alpha(alpha).scaleX(scale).scaleY(scale)
                    .setDuration(160).setInterpolator(Ui.spring()).start()
            }
            cell.isSelected = selected
            cell.findViewWithTag<View>("check").visibility = if (selected) View.VISIBLE else View.GONE
            bindVideoBadge(cell, item)
            cell.contentDescription = describe(item, key in favorites)
        }

        /** What a screen reader says; "selected" comes from the view's state. */
        private fun describe(item: PhotoItem, favorite: Boolean): String {
            val kind = getString(
                when {
                    item.isVideo -> R.string.video_description
                    MotionPhotos.isKnown(item) == true -> R.string.motion_photo
                    else -> R.string.image_description
                },
            )
            val parts = mutableListOf(kind, fullDateLabelOf(item.dateMs))
            val length = durationLabelOf(item.durationMs)
            if (length.isNotEmpty()) parts.add(length)
            if (favorite) parts.add(getString(R.string.favorite_state))
            return parts.joinToString(", ")
        }

        private fun tileRowView(row: Row.TileRow, convertView: View?): View {
            val tile = row.tile
            val cell = (convertView as? LinearLayout)?.takeIf { it.tag == "tile" }
                ?: LinearLayout(this@GalleryActivity).apply {
                    tag = "tile"
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(16), dp(6), dp(16), dp(10))
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    )
                    addView(ImageView(this@GalleryActivity).apply {
                        tag = "image"
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT, dp(190),
                        )
                        scaleType = ImageView.ScaleType.CENTER_CROP
                        setBackgroundColor(placeholderColor)
                        roundClip(14f)
                    })
                    addView(TextView(this@GalleryActivity).apply {
                        tag = "label"
                        setTextColor(fgColor)
                        textSize = 20f
                        setTypeface(typeface, android.graphics.Typeface.BOLD)
                        setPadding(0, dp(6), 0, 0)
                    })
                    addView(TextView(this@GalleryActivity).apply {
                        tag = "sub"
                        setTextColor(subColor)
                        textSize = 13f
                    })
                }
            val image = cell.findViewWithTag<ImageView>("image")
            cell.findViewWithTag<TextView>("label").text = tile.label
            cell.findViewWithTag<TextView>("sub").text = tile.subLabel
            image.contentDescription = getString(R.string.album_open_description, tile.label)
            tile.rep?.let { thumbLoader.into(image, it, 512) }
            cell.contentDescription = getString(R.string.album_open_description, tile.label)
            cell.setOnClickListener { onTileTap(tile) }
            return cell
        }

        private fun albumCardsView(row: Row.AlbumCards, convertView: View?): View {
            val rowView = (convertView as? LinearLayout)?.takeIf { it.tag == "albums" }
                ?: LinearLayout(this@GalleryActivity).apply {
                    tag = "albums"
                    orientation = LinearLayout.HORIZONTAL
                    setPadding(dp(12), dp(4), dp(12), dp(4))
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    )
                }
            while (rowView.childCount < 2) rowView.addView(newAlbumCard())
            for (i in 0 until 2) {
                val card = rowView.getChildAt(i) as LinearLayout
                val album = row.albums.getOrNull(i)
                bindAlbumCard(card, album)
            }
            return rowView
        }

        private fun newAlbumCard(): LinearLayout {
            val card = LinearLayout(this@GalleryActivity).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                    .apply { setMargins(dp(4), dp(4), dp(4), dp(4)) }
            }
            card.addView(ImageView(this@GalleryActivity).apply {
                tag = "image"
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(130))
                scaleType = ImageView.ScaleType.CENTER_CROP
                setBackgroundColor(placeholderColor)
                roundClip(10f)
            })
            card.addView(TextView(this@GalleryActivity).apply {
                tag = "title"
                setTextColor(fgColor)
                textSize = 14f
                setPadding(0, dp(5), 0, 0)
            })
            card.addView(TextView(this@GalleryActivity).apply {
                tag = "count"
                setTextColor(subColor)
                textSize = 12f
            })
            return card
        }

        private fun bindAlbumCard(card: LinearLayout, album: AlbumCard?) {
            val image = card.findViewWithTag<ImageView>("image")
            val title = card.findViewWithTag<TextView>("title")
            val count = card.findViewWithTag<TextView>("count")
            if (album == null) {
                card.visibility = View.INVISIBLE
                return
            }
            card.visibility = View.VISIBLE
            title.text = album.title
            count.text = photoCountLabel(album.count)
            image.contentDescription = getString(R.string.album_open_description, album.title)
            album.rep?.let { thumbLoader.into(image, it, 384) }
            card.contentDescription = getString(R.string.album_open_description, album.title)
            card.setOnClickListener {
                openAlbum(album.kind, album.folder)
            }
        }
    }

    private fun onTileTap(tile: Tile) {
        when (segment) {
            Segment.YEARS -> {
                filterYear = tile.year
                segment = Segment.MONTHS
            }
            Segment.MONTHS -> {
                filterMonth = tile.month
                segment = Segment.ALL
            }
            Segment.ALL -> Unit
        }
        rebuildRows()
        listView.post { listView.setSelection(0) }
    }

    private fun openPhoto(item: PhotoItem, cell: View) {
        val queue = currentList.ifEmpty { listOf(item) }
        val index = queue.indexOfFirst { it.uri == item.uri }.coerceAtLeast(0)
        val stamp = PhotoQueue.publish(queue)
        val intent = Intent(this, ViewerActivity::class.java).apply {
            data = item.uri
            putExtra(ViewerActivity.EXTRA_INDEX, index)
            putExtra(ViewerActivity.EXTRA_QUEUE_STAMP, stamp)
        }
        // The photo grows out of its place in the grid.
        val options = ActivityOptions.makeScaleUpAnimation(cell, 0, 0, cell.width, cell.height)
        startActivity(intent, options.toBundle())
    }

    /** Brings the photo that the viewer showed last into view. */
    private fun followViewer() {
        val uri = PhotoQueue.takeLastShown() ?: return
        val index = currentList.indexOfFirst { it.uri == uri }
        if (index < 0) return
        val row = rows.indexOfFirst { it is Row.PhotoRow && index in it.first until it.first + it.items.size }
        if (row >= 0 && row !in listView.firstVisiblePosition..listView.lastVisiblePosition) {
            listView.setSelectionFromTop(row, listView.height / 3)
        }
    }

    // ------------------------------------------------------------------
    // Selection mode

    private fun enterSelection(item: PhotoItem?) {
        selectionMode = true
        selectedUris.clear()
        item?.let { selectedUris.add(it.uri.toString()) }
        updateChrome()
        refreshSelection()
    }

    private fun exitSelectionQuiet() {
        selectionMode = false
        selectedUris.clear()
    }

    private fun exitSelection() {
        exitSelectionQuiet()
        updateChrome()
        refreshSelection()
    }

    private fun toggleSelect(item: PhotoItem) {
        val key = item.uri.toString()
        if (key in selectedUris) selectedUris.remove(key) else selectedUris.add(key)
        updateSelectionCount()
        refreshSelection()
    }

    private fun updateSelectionCount() {
        val count = selectedUris.size
        selectionCount.text = if (count == 0) getString(R.string.sel_none) else getString(R.string.sel_count, count)
        val all = count > 0 && count >= currentList.size
        selectAllButton.text = getString(if (all) R.string.select_none else R.string.select_all)
        selectAllButton.contentDescription = selectAllButton.text
        for (i in 0 until selectionBar.childCount) {
            val child = selectionBar.getChildAt(i)
            if (child === selectionCount) continue
            child.isEnabled = count > 0
            child.alpha = if (count > 0) 1f else 0.35f
        }
    }

    /** Shows the selection in the cells on screen; the rows do not change. */
    private fun refreshSelection() {
        val adapter = listView.adapter as? RowAdapter ?: return
        for (i in 0 until listView.childCount) {
            val row = listView.getChildAt(i) as? ViewGroup ?: continue
            for (j in 0 until row.childCount) {
                val cell = row.getChildAt(j) as? FrameLayout ?: continue
                val item = cell.getTag(R.id.cell_item) as? PhotoItem ?: continue
                adapter.bindSelection(cell, item, animate = true)
            }
        }
    }

    /** Selects what the grid shows, and nothing that a search or filter hides; or nothing. */
    private fun toggleSelectAll() {
        val all = selectedUris.size < currentList.size
        selectedUris.clear()
        if (all) currentList.mapTo(selectedUris) { it.uri.toString() }
        updateSelectionCount()
        refreshSelection()
    }

    // ---- Selecting by dragging sideways over the grid

    private var drag: DragSelection? = null
    private var dragStart = -1
    private var dragDownX = 0f
    private var dragX = 0f
    private var dragY = 0f
    private var dragAt = -1

    /** Near the top or bottom edge, the grid scrolls along with the drag. */
    private val dragScroll = object : Runnable {
        override fun run() {
            if (drag == null) return
            val zone = dp(96)
            val top = listView.paddingTop
            val bottom = listView.height - listView.paddingBottom
            val distance = when {
                dragY < top + zone -> dragY - (top + zone)
                dragY > bottom - zone -> dragY - (bottom - zone)
                else -> 0f
            }
            if (distance != 0f) {
                listView.scrollListBy((distance / zone * dp(14)).toInt())
                dragTo(dragX, dragY)
            }
            listView.postOnAnimation(this)
        }
    }

    /** Position in [currentList] under a point of the grid, or -1. */
    private fun gridPositionAt(x: Float, y: Float): Int {
        val position = listView.pointToPosition(x.toInt(), y.toInt())
        val row = rows.getOrNull(position) as? Row.PhotoRow ?: return -1
        val width = (listView.width - listView.paddingLeft - listView.paddingRight).coerceAtLeast(1)
        val fromLeft = (x - listView.paddingLeft) / width
        val fromStart = if (listView.layoutDirection == View.LAYOUT_DIRECTION_RTL) 1f - fromLeft else fromLeft
        val column = (fromStart * cols).toInt().coerceIn(0, row.items.size - 1)
        return row.first + column
    }

    /** Follows a touch in selection mode. Returns true once it is a drag. */
    private fun handleDragSelection(ev: MotionEvent): Boolean {
        listView.getLocationOnScreen(dragOrigin)
        val x = ev.rawX - dragOrigin[0]
        val y = ev.rawY - dragOrigin[1]
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                endDrag()
                dragStart = if (selectionMode && pinchAllowed) gridPositionAt(x, y) else -1
                dragDownX = x
                dragY = y
            }
            MotionEvent.ACTION_POINTER_DOWN -> endDrag()
            MotionEvent.ACTION_MOVE -> {
                if (drag != null) {
                    dragTo(x, y)
                    return true
                }
                if (dragStart < 0) return false
                val dx = kotlin.math.abs(x - dragDownX)
                val dy = kotlin.math.abs(y - dragY)
                if (dy > bottomTouchSlop && dy >= dx) {
                    // This one scrolls.
                    dragStart = -1
                } else if (dx > bottomTouchSlop) {
                    val keys = currentList.map { it.uri.toString() }
                    if (dragStart !in keys.indices) return false
                    drag = DragSelection(LinkedHashSet(selectedUris), keys, dragStart)
                    dragAt = -1
                    // The cell under the finger must not take this for a click.
                    val cancel = MotionEvent.obtain(ev).apply { action = MotionEvent.ACTION_CANCEL }
                    super.dispatchTouchEvent(cancel)
                    cancel.recycle()
                    listView.postOnAnimation(dragScroll)
                    dragTo(x, y)
                    return true
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                val dragged = drag != null
                endDrag()
                return dragged
            }
        }
        return false
    }

    private val dragOrigin = IntArray(2)

    private fun dragTo(x: Float, y: Float) {
        dragX = x
        dragY = y
        val position = gridPositionAt(x, y)
        if (position < 0 || position == dragAt) return
        dragAt = position
        val selection = drag?.at(position) ?: return
        if (selection == selectedUris) return
        selectedUris.clear()
        selectedUris.addAll(selection)
        listView.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        updateSelectionCount()
        refreshSelection()
    }

    private fun endDrag() {
        drag = null
        dragStart = -1
        listView.removeCallbacks(dragScroll)
    }

    private fun favoriteSelected() {
        if (selectedUris.isEmpty()) return
        repository.addFavorites(selectedUris)
        favorites = repository.favoriteUris()
        Toast.makeText(this, resources.getQuantityString(R.plurals.favorites_added, selectedUris.size, selectedUris.size), Toast.LENGTH_SHORT).show()
        exitSelection()
        rebuildRows()
    }

    private fun shareSelected() {
        if (selectedUris.isEmpty()) return
        val chosen = allItems.filter { it.uri.toString() in selectedUris }
        if (chosen.isEmpty()) return
        ShareSheet(
            this,
            chosen,
            chosen.mapTo(LinkedHashSet()) { it.uri.toString() },
            thumbLoader,
        ) {
            if (selectionMode) exitSelection()
        }.show()
    }

    /**
     * Items of the media library go to the system's trash on API 30+, where
     * "Recently Deleted" finds them, after the system has asked.  Everything
     * else is gone at once, so for that the app asks itself.
     */
    private fun confirmDeleteSelected() = withSelectedFiles { files ->
        if (files.hasMore) confirmWithVideos(files) { confirmDelete(files.uris) } else confirmDelete(files.uris)
    }

    /** Says how many files are deleted when that is more than what is selected. */
    private fun confirmWithVideos(files: PhotoRepository.FileSet, action: () -> Unit) {
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.delete_confirm_title))
            .setMessage(resources.getQuantityString(R.plurals.delete_with_videos, files.items, files.items, files.uris.size))
            .setPositiveButton(getString(R.string.delete)) { _, _ -> action() }
            .setNegativeButton(getString(R.string.cancel), null)
            .show()
    }

    /** Runs [action] with all files of what is selected; Live Photos have two. */
    private fun withSelectedFiles(action: (PhotoRepository.FileSet) -> Unit) {
        val keys = selectedUris.toSet()
        if (keys.isEmpty()) return
        val items = if (albumKind == AlbumKind.DELETED) trashedItems else allItems
        try {
            loadExecutor.execute {
                val files = repository.filesOf(items, keys)
                runOnUiThread { if (!isDestroyed && selectedUris == keys) action(files) }
            }
        } catch (_: RejectedExecutionException) {
            // Activity destroyed.
        }
    }

    private fun confirmDelete(uris: List<Uri>) {
        if (albumKind == AlbumKind.DELETED) {
            requestFromSystem(uris) { MediaStore.createDeleteRequest(contentResolver, it) }
            return
        }
        val (media, other) = uris.partition { Build.VERSION.SDK_INT >= 30 && repository.isMediaStoreUri(it) }
        if (other.isEmpty()) {
            trash(media)
            return
        }
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.delete_confirm_title))
            .setMessage(resources.getQuantityString(R.plurals.delete_forever_body, other.size, other.size))
            .setPositiveButton(getString(R.string.delete)) { _, _ ->
                deleteForever(other)
                if (media.isEmpty()) exitSelection() else trash(media)
            }
            .setNegativeButton(getString(R.string.cancel), null)
            .show()
    }

    private fun trash(uris: List<Uri>) =
        requestFromSystem(uris) { MediaStore.createTrashRequest(contentResolver, it, true) }

    private fun restoreSelected() = withSelectedFiles { files ->
        requestFromSystem(files.uris) { MediaStore.createTrashRequest(contentResolver, it, false) }
    }

    /** Shows the system's question; the selection stays until it is answered. */
    private fun requestFromSystem(uris: List<Uri>, create: (List<Uri>) -> PendingIntent) {
        if (uris.isEmpty()) return
        try {
            val request = create(uris.take(MAX_REQUEST))
            @Suppress("DEPRECATION")
            startIntentSenderForResult(request.intentSender, REQUEST_DELETE_MEDIA, null, 0, 0, 0, null)
        } catch (_: Exception) {
            Toast.makeText(this, getString(R.string.delete_failed), Toast.LENGTH_LONG).show()
        }
    }

    private fun deleteForever(uris: List<Uri>) {
        if (Build.VERSION.SDK_INT < 29 && uris.any { repository.isMediaStoreUri(it) } &&
            checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED
        ) {
            deleteAfterPermission = uris
            requestPermissions(arrayOf(Manifest.permission.WRITE_EXTERNAL_STORAGE), REQUEST_WRITE_STORAGE)
            return
        }
        deleteDirectly(uris)
    }

    /** What the user confirmed to delete, while the permission for it is asked. */
    private var deleteAfterPermission: List<Uri> = emptyList()

    private fun deleteDirectly(uris: List<Uri>) {
        if (uris.isEmpty()) return
        try {
            loadExecutor.execute {
                var ok = 0
                for (uri in uris) if (repository.deleteDirect(uri)) ok++
                val success = ok == uris.size
                runOnUiThread {
                    if (isDestroyed) return@runOnUiThread
                    Toast.makeText(
                        this,
                        getString(if (success) R.string.delete_done else R.string.delete_failed),
                        Toast.LENGTH_LONG,
                    ).show()
                    reloadItems()
                }
            }
        } catch (_: RejectedExecutionException) {
            // Activity destroyed.
        }
    }

    // ------------------------------------------------------------------
    // SAF picker (imports)

    private fun openPicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
            putExtra(
                Intent.EXTRA_MIME_TYPES,
                arrayOf(
                    "image/heic", "image/heif", "image/heif-sequence", "image/avif",
                    "image/jpeg", "image/png", "image/webp", "image/gif", "image/*", "video/*",
                ),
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
        when (requestCode) {
            REQUEST_OPEN_DOCUMENT -> {
                if (resultCode != RESULT_OK || data == null) return
                val uris = mutableListOf<Uri>()
                val clip = data.clipData
                if (clip != null) {
                    for (i in 0 until clip.itemCount) clip.getItemAt(i).uri?.let { uris.add(it) }
                }
                if (uris.isEmpty()) data.data?.let { uris.add(it) }
                if (uris.isEmpty()) return
                for (uri in uris) {
                    repository.takePersistable(uri)
                    repository.addRecent(uri)
                }
                val stamp = PhotoQueue.publish(repository.resolveUris(uris))
                startActivity(Intent(this, ViewerActivity::class.java).apply {
                    putExtra(ViewerActivity.EXTRA_INDEX, 0)
                    putExtra(ViewerActivity.EXTRA_QUEUE_STAMP, stamp)
                })
            }
            REQUEST_DELETE_MEDIA -> if (resultCode == RESULT_OK) {
                val recoverable = albumKind != AlbumKind.DELETED
                exitSelection()
                if (recoverable) Toast.makeText(this, getString(R.string.moved_to_deleted), Toast.LENGTH_SHORT).show()
                reloadItems()
            }
        }
    }

    private companion object {
        const val REQUEST_OPEN_DOCUMENT = 1001
        const val REQUEST_MEDIA_PERMISSION = 2001
        const val REQUEST_DELETE_MEDIA = 3001
        const val REQUEST_WRITE_STORAGE = 3002
        const val STATE_COLUMNS = "columns"
        const val STATE_TAB = "tab"
        const val STATE_SEGMENT = "segment"
        const val STATE_ALBUM = "album"
        const val STATE_FOLDER = "folder"
        const val STATE_QUERY = "query"
        const val STATE_YEAR = "year"
        const val STATE_MONTH = "month"
        const val STATE_POSITION = "position"

        /** Most items that the system takes in one request. */
        const val MAX_REQUEST = 2000
        const val RECENTS_WINDOW_MS = 30L * 24 * 3600 * 1000
    }
}
