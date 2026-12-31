package org.opencodecs.ocphotos

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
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

    private val native = HeicNative()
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
    private lateinit var segmentRow: LinearLayout
    private lateinit var segYears: TextView
    private lateinit var segMonths: TextView
    private lateinit var segAll: TextView
    private lateinit var albumBar: LinearLayout
    private lateinit var albumBarText: TextView
    private lateinit var searchBar: LinearLayout
    private lateinit var searchInput: EditText
    private lateinit var selectionBar: LinearLayout
    private lateinit var selectionCount: TextView
    private lateinit var listView: ListView
    private lateinit var contentFrame: android.widget.FrameLayout
    private lateinit var tabWrapper: LinearLayout
    private lateinit var emptyView: LinearLayout
    private lateinit var emptyTitle: TextView
    private lateinit var emptyBody: TextView
    private lateinit var grantButton: TextView
    private lateinit var tabBar: LinearLayout
    private lateinit var tabLibrary: LinearLayout
    private lateinit var tabCollections: LinearLayout
    private lateinit var searchCancel: TextView

    private enum class Tab { LIBRARY, COLLECTIONS, SEARCH }
    private enum class Segment { YEARS, MONTHS, ALL }

    private var tab = Tab.LIBRARY
    private var segment = Segment.ALL
    private var albumKind: AlbumKind? = null
    private var filterYear: String? = null
    private var filterMonth: String? = null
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
                    densityScale > 1.30f && cols > MIN_COLS -> cols - 1
                    densityScale < 0.72f && cols < MAX_COLS -> cols + 1
                    else -> cols
                }
                if (nextCols != cols) {
                    cols = nextCols
                    densityScale = 1f
                    applyGridDensity()
                }
                return true
            }
        })
    }

    private var cols: Int = 3
    private var allItems: List<PhotoItem> = emptyList()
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
    private val accentColor: Int = Ui.accent
    private val placeholderColor: Int get() = Ui.cellPlaceholder(this)

    private sealed class Row {
        data class Header(val text: String) : Row()
        data class PhotoRow(val items: List<PhotoItem>) : Row()
        data class TileRow(val tile: Tile) : Row()
        data class AlbumCards(val albums: List<AlbumCard>) : Row()
        data class UtilityRow(val utility: Utility) : Row()
        data class SectionHeader(val text: String) : Row()
    }

    private data class Tile(
        val label: String,
        val subLabel: String,
        val rep: PhotoItem?,
        val year: String?,
        val monthKey: String?,
    )

    private data class AlbumCard(val kind: AlbumKind, val title: String, val count: Int, val rep: PhotoItem?)

    private data class Utility(val title: String, val count: Int, val glyph: Int, val kind: AlbumKind?)

    private enum class AlbumKind { FAVORITES, RECENTS, SAVED, SCREENSHOTS, ALL, CAPTURED, SHARED, MEDIA_PHOTOS, MEDIA_VIDEOS, MEDIA_GIFS }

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
        return super.dispatchTouchEvent(ev)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        repository = PhotoRepository(applicationContext)
        thumbLoader = ThumbLoader(applicationContext, native)
        // Re-blur the header once freshly decoded thumbnails finish fading in.
        thumbLoader.onPublished = {
            mainHandler.removeCallbacks(blurRefresh)
            mainHandler.postDelayed(blurRefresh, 200L)
        }
        cols = if (resources.configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE) 5 else 3
        buildUi()
        reloadItems()
    }

    override fun onResume() {
        super.onResume()
        // Returning from the viewer's immersive mode must restore the
        // system bars over the gallery's edge-to-edge background.
        Ui.setSystemBarsHidden(this, false, isNight)
        if (::repository.isInitialized) reloadItems()
    }

    override fun onDestroy() {
        loadExecutor.shutdownNow()
        if (::thumbLoader.isInitialized) thumbLoader.shutdown()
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
            addView(GlyphView(this@GalleryActivity, Glyphs.CHEVRON_RIGHT).apply {
                color = accentColor
                rotation = 180f
                layoutParams = FrameLayout.LayoutParams(dp(16), dp(16), Gravity.CENTER)
            })
            setPadding(dp(2), dp(8), dp(8), dp(8))
            Ui.pressFeedback(this)
            setOnClickListener { closeAlbumFilter() }
        }
        titleBar.addView(titleBack)
        titleView = TextView(this).apply {
            text = getString(R.string.tab_library)
            setTextColor(fgColor)
            textSize = 34f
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
        titleBar.addView(menuButton)
        titleBar.addView(selectButton)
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
            setPadding(dp(12), dp(8), dp(12), dp(8))
            addView(GlyphView(this@GalleryActivity, Glyphs.CLOSE).apply {
                color = accentColor
                layoutParams = LinearLayout.LayoutParams(dp(14), dp(14))
            })
            setOnClickListener {
                albumKind = null; filterYear = null; filterMonth = null; rebuildRows()
            }
        }
        albumBar.addView(albumBarText)
        albumBar.addView(clearFilter)
        headerWrapper.addView(albumBar)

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
            minHeight = dp(40)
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
            minHeight = dp(40)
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
            setPadding(dp(12), dp(12), dp(12), dp(12))
            setOnClickListener { requestMediaPermission() }
        }
        val emptyOpen = TextView(this).apply {
            text = getString(R.string.open_image)
            contentDescription = getString(R.string.open_image)
            setTextColor(accentColor)
            textSize = 16f
            gravity = Gravity.CENTER
            setPadding(dp(12), dp(12), dp(12), dp(12))
            setOnClickListener { openPicker() }
        }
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
            if (listView.paddingTop != top) {
                listView.setPadding(0, top, 0, listBottomPad)
            }
            val lp = blurView.layoutParams
            if (lp.height != top) {
                lp.height = top
                blurView.layoutParams = lp
                blurView.markDirty()
            }
        }
        root.addView(contentHost)

        //__CHUNK2__

        selectionBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(barColor)
            setPadding(dp(8), dp(2), dp(8), dp(2))
            visibility = View.GONE
        }
        selectionCount = TextView(this).apply {
            setTextColor(fgColor)
            textSize = 17f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(dp(10), 0, 0, 0)
            contentDescription = getString(R.string.sel_count, 0)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        selectionBar.addView(selectionCount)
        selectionBar.addView(selectionAction(getString(R.string.select_all), getString(R.string.select_all)) { selectAll() })
        selectionBar.addView(selectionAction(getString(R.string.favorite_add), getString(R.string.favorite_add)) { favoriteSelected() })
        selectionBar.addView(selectionAction(getString(R.string.share), getString(R.string.share)) { shareSelected() })
        selectionBar.addView(selectionAction(getString(R.string.delete), getString(R.string.delete)) { confirmDeleteSelected() })
        selectionBar.addView(selectionAction(getString(R.string.cancel), getString(R.string.cancel)) { exitSelection() })
        val selectionScroll = android.widget.HorizontalScrollView(this).apply { addView(selectionBar) }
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
        updateChrome()
    }

    /** Glass capsule/button label ("Select"). */
    private fun pillTextButton(label: String, round: Boolean, onClick: () -> Unit): TextView =
        TextView(this).apply {
            text = label
            contentDescription = label
            textSize = 16f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setTextColor(if (round) fgColor else accentColor)
            gravity = Gravity.CENTER
            minHeight = dp(40)
            minWidth = dp(44)
            setPadding(dp(if (round) 16 else 8), 0, dp(if (round) 16 else 8), 0)
            if (round) {
                background = Ui.frosted(this@GalleryActivity, 20f)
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
            minimumWidth = dp(40)
            minimumHeight = dp(40)
            setPadding(dp(10), 0, dp(10), 0)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            background = Ui.frosted(this@GalleryActivity, 20f)
            addView(GlyphView(this@GalleryActivity, glyph).apply {
                color = fgColor
                layoutParams = LinearLayout.LayoutParams(dp(20), dp(20))
            })
            Ui.pressFeedback(this)
            setOnClickListener { onClick() }
        }

    private fun segmentButton(label: String, onClick: () -> Unit): TextView = TextView(this).apply {
        text = label
        contentDescription = label
        textSize = 14f
        setTextColor(subColor)
        gravity = Gravity.CENTER
        minHeight = dp(38)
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
            textSize = 10f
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

    private fun selectionAction(label: String, description: String, onClick: () -> Unit): TextView = TextView(this).apply {
        text = label
        contentDescription = description
        textSize = 15f
        setTextColor(accentColor)
        minHeight = dp(44)
        gravity = Gravity.CENTER
        setPadding(dp(10), 0, dp(10), 0)
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
        )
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

    override fun onBackPressed() {
        when {
            selectionMode -> exitSelection()
            tab == Tab.SEARCH -> closeSearch()
            albumKind != null -> closeAlbumFilter()
            else -> super.onBackPressed()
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

    private fun requestMediaPermission() {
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
        if (requestCode == REQUEST_MEDIA_PERMISSION) reloadItems()
    }

    private fun reloadItems() {
        if (!::listView.isInitialized) return
        val gen = ++reloadGeneration
        val granted = hasMediaPermission()
        try {
            loadExecutor.execute {
                val loaded = try {
                    repository.loadItems(granted)
                } catch (_: Exception) {
                    emptyList()
                }
                val favs = repository.favoriteUris()
                runOnUiThread {
                    if (gen != reloadGeneration || isDestroyed) return@runOnUiThread
                    allItems = loaded
                    favorites = favs
                    rebuildRows()
                }
            }
        } catch (_: RejectedExecutionException) {
            // Activity destroyed; the next resume reloads.
        }
    }

    //__CHUNK2__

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
                        cols = if (resources.configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE) 5 else 3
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
        },
    )

    /** "1 photo" / "12 photos" (pluralization was a review finding). */
    private fun photoCountLabel(count: Int): String =
        if (count == 1) getString(R.string.one_photo) else getString(R.string.many_photos, count)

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
    }

    private fun filteredBase(): List<PhotoItem> {
        var list = allItems
        albumKind?.let { kind -> list = list.filter { albumMatches(kind, it, recentUriSet()) } }
        if (tab == Tab.SEARCH && searchQuery.isNotBlank()) {
            val q = searchQuery.lowercase()
            list = list.filter {
                it.name.lowercase().contains(q) || monthLabelOf(it.dateMs).lowercase().contains(q)
            }
        }
        return list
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
                        built.addAll(albumCards.chunked(2).map { Row.AlbumCards(it) })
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
                        built.addAll(mediaCards.chunked(2).map { Row.AlbumCards(it) })
                    }
                    val utilities = listOf(
                        Utility(getString(R.string.collection_all_photos), allItems.size, Glyphs.LIBRARY, AlbumKind.ALL),
                        Utility(getString(R.string.collection_captured), itemsOf(AlbumKind.CAPTURED).size, Glyphs.CHECK, AlbumKind.CAPTURED),
                        Utility(getString(R.string.collection_shared_folders), itemsOf(AlbumKind.SHARED).size, Glyphs.CHEVRON_RIGHT, AlbumKind.SHARED),
                    ).filter { it.count > 0 }
                    if (utilities.isNotEmpty()) {
                        built.add(Row.SectionHeader(getString(R.string.section_utilities)))
                        utilities.forEach { built.add(Row.UtilityRow(it)) }
                    }
                } else {
                    // A tapped collection drills in without leaving its
                    // tab: the Collections list becomes the album's grid.
                    var base = filteredBase()
                    when (segment) {
                        Segment.YEARS -> {
                            val byYear = base.groupBy { yearLabelOf(it.dateMs) }
                            val sortedYears = byYear.keys.sortedDescending()
                            val tiles = sortedYears.map { year ->
                                val items = byYear.getValue(year)
                                Tile(year, photoCountLabel(items.size), items.firstOrNull(), year, null)
                            }
                            built.addAll(tiles.map { Row.TileRow(it) })
                        }
                        Segment.MONTHS -> {
                            filterYear?.let { y -> base = base.filter { yearLabelOf(it.dateMs) == y } }
                            val byMonth = base.groupBy { monthKeyOf(it.dateMs) }
                            val sortedKeys = byMonth.keys.sortedDescending()
                            val tiles = sortedKeys.map { key ->
                                val items = byMonth.getValue(key)
                                Tile(monthLabelOf(items.first().dateMs), photoCountLabel(items.size), items.firstOrNull(), null, key)
                            }
                            built.addAll(tiles.map { Row.TileRow(it) })
                        }
                        Segment.ALL -> {
                            var filtered = base
                            filterYear?.let { y -> filtered = filtered.filter { yearLabelOf(it.dateMs) == y } }
                            filterMonth?.let { m -> filtered = filtered.filter { monthKeyOf(it.dateMs) == m } }
                            currentList = filtered
                            var currentMonth: String? = null
                            val monthItems = mutableListOf<PhotoItem>()
                            fun flushMonth() {
                                if (monthItems.isNotEmpty()) {
                                    built.add(Row.Header(monthLabelOf(monthItems.first().dateMs)))
                                    monthItems.chunked(cols).forEach { built.add(Row.PhotoRow(it)) }
                                    monthItems.clear()
                                }
                            }
                            for (item in filtered) {
                                val label = monthLabelOf(item.dateMs)
                                if (label != currentMonth) {
                                    flushMonth()
                                    currentMonth = label
                                }
                                monthItems.add(item)
                            }
                            flushMonth()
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
            drilled -> albumTitle(albumKind!!)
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
        selectButton.visibility = if (selectionMode || tab == Tab.COLLECTIONS) View.GONE else View.VISIBLE
        menuButton.visibility = if (selectionMode) View.GONE else View.VISIBLE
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
            albumKind?.let { append(albumTitle(it)) }
            filterMonth?.let { key ->
                if (isNotEmpty()) append(", ")
                val parsed = runCatching {
                    java.text.SimpleDateFormat("yyyy-MM", java.util.Locale.US).parse(key)
                }.getOrNull()
                append(if (parsed != null) monthLabelOf(parsed.time) else key)
            }
            filterYear?.let { if (isNotEmpty()) append(", "); append(it) }
        }
        if (::albumBar.isInitialized) {
            albumBar.visibility = if (filterText.isNotBlank()) View.VISIBLE else View.GONE
            albumBarText.text = filterText
        }
        if (::selectionBar.isInitialized) {
            selectionBar.visibility = if (selectionMode) View.VISIBLE else View.GONE
            // Selection actions replace the tab bar while active (iOS).
            if (::tabWrapper.isInitialized) {
                tabWrapper.visibility = if (selectionMode) View.GONE else View.VISIBLE
            }
            selectionCount.text = getString(R.string.sel_count, selectedUris.size)
            selectionCount.contentDescription = getString(R.string.sel_count, selectedUris.size)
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
            when {
                searching -> {
                    emptyTitle.text = getString(R.string.no_search_results)
                    emptyBody.text = ""
                    grantButton.visibility = View.GONE
                }
                !hasMediaPermission() && allItems.isEmpty() -> {
                    emptyTitle.text = getString(R.string.media_permission_body)
                    emptyBody.text = getString(R.string.empty_library_body)
                    grantButton.visibility = View.VISIBLE
                }
                else -> {
                    emptyTitle.text = getString(R.string.empty_library_title)
                    emptyBody.text = getString(R.string.empty_library_body)
                    grantButton.visibility = View.GONE
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Adapter

    private inner class RowAdapter : BaseAdapter() {
        override fun getCount(): Int = rows.size
        override fun getItem(position: Int): Row = rows[position]
        override fun getItemId(position: Int): Long = position.toLong()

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
            return view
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
                    layoutParams = LinearLayout.LayoutParams(dp(14), dp(14))
                })
                contentDescription = "${utility.title}, ${photoCountLabel(utility.count)}"
                setOnClickListener {
                    utility.kind?.let { kind ->
                        albumKind = kind
                        filterYear = null; filterMonth = null
                        segment = Segment.ALL
                        rebuildRows()
                        listView.post { listView.setSelection(0) }
                    }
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
            val metrics = resources.displayMetrics
            val cellPx = (metrics.widthPixels / cols).coerceAtLeast(dp(48))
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
            }
            cell.addView(ImageView(this@GalleryActivity).apply {
                tag = "image"
                layoutParams = FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
                )
                scaleType = ImageView.ScaleType.CENTER_CROP
            })
            cell.addView(GlyphView(this@GalleryActivity, Glyphs.HEART).apply {
                tag = "fav"
                color = Ui.favorite
                layoutParams = FrameLayout.LayoutParams(dp(14), dp(14), Gravity.TOP or Gravity.START)
                    .apply { setMargins(dp(6), dp(6), 0, 0) }
                contentDescription = getString(R.string.favorite_add)
            })
            // Bottom-right badge marks video rows: play glyph + length
            // ("0:28"), so a video is recognizable at a glance (iOS style).
            cell.addView(LinearLayout(this@GalleryActivity).apply {
                tag = "video"
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(4), dp(1), dp(5), dp(1))
                background = Ui.rounded(this@GalleryActivity, 0x99000000.toInt(), 7f)
                layoutParams = FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    Gravity.BOTTOM or Gravity.END,
                ).apply { setMargins(0, 0, dp(5), dp(5)) }
                visibility = View.GONE
                addView(GlyphView(this@GalleryActivity, Glyphs.PLAY).apply {
                    color = Color.WHITE
                    layoutParams = LinearLayout.LayoutParams(dp(8), dp(8))
                })
                addView(TextView(this@GalleryActivity).apply {
                    tag = "duration"
                    setTextColor(Color.WHITE)
                    textSize = 10f
                    includeFontPadding = false
                    setPadding(dp(3), 0, 0, 0)
                })
            })
            cell.addView(FrameLayout(this@GalleryActivity).apply {
                tag = "check"
                layoutParams = FrameLayout.LayoutParams(dp(22), dp(22), Gravity.BOTTOM or Gravity.END)
                    .apply { setMargins(0, 0, dp(5), dp(5)) }
                background = Ui.rounded(this@GalleryActivity, accentColor, 11f)
                contentDescription = getString(R.string.selected_description)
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
            // The selection check occupies the same corner; one or the other.
            if (!item.isVideo || selectionMode) {
                badge.visibility = View.GONE
                return
            }
            badge.visibility = View.VISIBLE
            val label = badge.findViewWithTag<TextView>("duration") ?: return
            val known = item.durationMs.takeIf { it > 0 } ?: durationCache[item.uri.toString()]
            if (known != null) {
                label.text = durationLabelOf(known)
                badge.contentDescription = getString(R.string.media_videos) + " " + label.text
                return
            }
            label.text = ""
            badge.contentDescription = getString(R.string.media_videos)
            badge.tag = item.uri.toString()
            val uri = item.uri
            val key = uri.toString()
            runCatching {
                loadExecutor.execute {
                    val ms = ImageDecoder.videoDurationMs(applicationContext, uri)
                    if (ms <= 0) return@execute
                    runOnUiThread {
                        durationCache[key] = ms
                        // The cell may have been recycled meanwhile.
                        if (badge.tag != key) return@runOnUiThread
                        label.text = durationLabelOf(ms)
                        badge.contentDescription = getString(R.string.media_videos) + " " + label.text
                    }
                }
            }
        }

        private fun bindPhotoCell(cell: FrameLayout, item: PhotoItem?, cellPx: Int) {
            val image = cell.findViewWithTag<ImageView>("image")
            val fav = cell.findViewWithTag<GlyphView>("fav")
            val check = cell.findViewWithTag<FrameLayout>("check")
            if (item == null) {
                cell.visibility = View.INVISIBLE
                return
            }
            cell.visibility = View.VISIBLE
            // iOS checkmark selection: dim + scale the tile while selected.
            val selected = item.uri.toString() in selectedUris
            cell.animate().cancel()
            if (selectionMode) {
                cell.alpha = if (selected) 0.7f else 1f
                cell.scaleX = if (selected) 0.92f else 1f
                cell.scaleY = if (selected) 0.92f else 1f
            } else {
                cell.alpha = 1f
                cell.scaleX = 1f
                cell.scaleY = 1f
            }
            image.contentDescription = getString(R.string.photo_cell_description, item.name)
            thumbLoader.into(image, item, cellPx.coerceAtMost(512))
            fav.visibility = if (item.uri.toString() in favorites) View.VISIBLE else View.GONE
            bindVideoBadge(cell, item)
            check.visibility = if (selectionMode && selected) View.VISIBLE else View.GONE
            cell.setOnClickListener {
                if (selectionMode) {
                    toggleSelect(item)
                    if (selectedUris.isNotEmpty()) {
                        val nowSelected = item.uri.toString() in selectedUris
                        cell.animate().alpha(if (nowSelected) 0.7f else 1f)
                            .scaleX(if (nowSelected) 0.92f else 1f)
                            .scaleY(if (nowSelected) 0.92f else 1f)
                            .setDuration(160).setInterpolator(Ui.spring()).start()
                    }
                } else {
                    openPhoto(item)
                }
            }
            cell.setOnLongClickListener {
                // A pinch can also trip ListView's long press; only enter
                // selection on a real single-finger press.
                if (!selectionMode && !pinchDetector.isInProgress && !multiTouchActive) enterSelection(item)
                true
            }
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
            image.setImageBitmap(null)
            tile.rep?.let { thumbLoader.into(image, it, 640) }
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
            image.setImageBitmap(null)
            album.rep?.let { thumbLoader.into(image, it, 512) }
            card.contentDescription = getString(R.string.album_open_description, album.title)
            card.setOnClickListener {
                albumKind = album.kind
                filterYear = null; filterMonth = null
                segment = Segment.ALL
                rebuildRows()
                listView.post { listView.setSelection(0) }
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
                filterMonth = tile.monthKey
                segment = Segment.ALL
            }
            Segment.ALL -> Unit
        }
        rebuildRows()
        listView.post { listView.setSelection(0) }
    }

    private fun openPhoto(item: PhotoItem) {
        val queue = currentList.ifEmpty { listOf(item) }
        val index = queue.indexOfFirst { it.uri == item.uri }.coerceAtLeast(0)
        val stamp = PhotoQueue.publish(queue)
        val intent = Intent(this, ViewerActivity::class.java).apply {
            putExtra(ViewerActivity.EXTRA_INDEX, index)
            putExtra(ViewerActivity.EXTRA_QUEUE_STAMP, stamp)
        }
        startActivity(intent)
    }

    // ------------------------------------------------------------------
    // Selection mode

    private fun enterSelection(item: PhotoItem?) {
        selectionMode = true
        selectedUris.clear()
        item?.let { selectedUris.add(it.uri.toString()) }
        rebuildRows()
    }

    private fun exitSelectionQuiet() {
        selectionMode = false
        selectedUris.clear()
    }

    private fun exitSelection() {
        exitSelectionQuiet()
        rebuildRows()
    }

    private fun toggleSelect(item: PhotoItem) {
        val key = item.uri.toString()
        if (key in selectedUris) selectedUris.remove(key) else selectedUris.add(key)
        if (selectedUris.isEmpty()) exitSelection() else rebuildRows()
    }

    /** Selects every photo the current segment/filters show (Years/Months included). */
    private fun selectAll() {
        selectedUris.clear()
        val recents = recentUriSet()
        var list = allItems
        albumKind?.let { kind -> list = list.filter { albumMatches(kind, it, recents) } }
        filterYear?.let { y -> list = list.filter { yearLabelOf(it.dateMs) == y } }
        filterMonth?.let { m -> list = list.filter { monthKeyOf(it.dateMs) == m } }
        list.mapTo(selectedUris) { it.uri.toString() }
        rebuildRows()
    }

    private fun favoriteSelected() {
        if (selectedUris.isEmpty()) return
        for (key in selectedUris) {
            runCatching { Uri.parse(key) }.getOrNull()?.let { repository.setFavorite(it, true) }
        }
        favorites = repository.favoriteUris()
        Toast.makeText(this, getString(R.string.favorite_added_count, selectedUris.size), Toast.LENGTH_SHORT).show()
        exitSelection()
    }

    private fun shareSelected() {
        if (selectedUris.isEmpty()) return
        val chosen = selectedUris.mapNotNull { key ->
            allItems.firstOrNull { it.uri.toString() == key }
        }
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

    private fun confirmDeleteSelected() {
        if (selectedUris.isEmpty()) return
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.delete_confirm_title))
            .setMessage(getString(R.string.delete_confirm_body))
            .setPositiveButton(getString(R.string.delete)) { _, _ -> deleteSelected() }
            .setNegativeButton(getString(R.string.close), null)
            .show()
    }

    /**
     * Partitioned delete: MediaStore rows go through the system delete
     * request on API 30+, everything else (SAF/file imports) directly on
     * the worker.  API 26-28 needs WRITE_EXTERNAL_STORAGE for media rows.
     */
    private fun deleteSelected() {
        val uris = selectedUris.mapNotNull { runCatching { Uri.parse(it) }.getOrNull() }
        if (uris.isEmpty()) return
        val media = uris.filter { repository.isMediaStoreUri(it) }
        val other = uris.filter { !repository.isMediaStoreUri(it) }
        if (Build.VERSION.SDK_INT < 29 && media.isNotEmpty() &&
            checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(arrayOf(Manifest.permission.WRITE_EXTERNAL_STORAGE), REQUEST_WRITE_STORAGE)
            Toast.makeText(this, getString(R.string.save_permission_needed), Toast.LENGTH_LONG).show()
            return
        }
        if (Build.VERSION.SDK_INT >= 30 && media.isNotEmpty()) {
            try {
                val request = MediaStore.createDeleteRequest(contentResolver, media)
                @Suppress("DEPRECATION")
                startIntentSenderForResult(request.intentSender, REQUEST_DELETE_MEDIA, null, 0, 0, 0, null)
                if (other.isEmpty()) {
                    exitSelection()
                    return
                }
                deleteDirectly(other)
                exitSelection()
                return
            } catch (_: Exception) {
                // Fall through to direct deletes below.
            }
        }
        deleteDirectly(uris)
        exitSelection()
    }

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
                    "image/jpeg", "image/png", "image/webp", "image/gif", "image/*",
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
            REQUEST_DELETE_MEDIA, REQUEST_WRITE_STORAGE -> reloadItems()
        }
    }

    private companion object {
        const val REQUEST_OPEN_DOCUMENT = 1001
        const val REQUEST_MEDIA_PERMISSION = 2001
        const val REQUEST_DELETE_MEDIA = 3001
        const val REQUEST_WRITE_STORAGE = 3002
        const val MIN_COLS = 2
        const val MAX_COLS = 6
        const val RECENTS_WINDOW_MS = 30L * 24 * 3600 * 1000
    }
}
