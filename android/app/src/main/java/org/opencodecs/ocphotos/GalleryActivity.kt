package org.opencodecs.ocphotos

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.ViewGroup
import android.widget.BaseAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ListView
import android.widget.TextView
import android.widget.Toast
import java.util.concurrent.Executors

/**
 * OC Photos library screen (the launcher activity): an iPhone
 * Photos-style tabbed gallery over MediaStore plus SAF imports.
 *
 * Tabs: **Library** (Years / Months / All Photos segmented levels,
 * date-grouped grid, pinch to change column density, long-press
 * selection mode), **Albums** (Favorites, Recents, HEIC/JPEG/PNG
 * smart categories, Saved by OC Photos, Screenshots), and **Search**
 * (name/date text filter).  Tapping a photo opens [ViewerActivity]
 * with the current filtered list as the swipe queue.
 *
 * Framework widgets only (ListView rows of ImageViews): no RecyclerView,
 * no AndroidX.  All thumbnail/decode work runs on the [ThumbLoader]
 * pool or a single-thread executor; nothing decodes on the main thread.
 */
class GalleryActivity : Activity() {

    private val native = HeicNative()
    private val loadExecutor = Executors.newSingleThreadExecutor()
    private lateinit var thumbLoader: ThumbLoader
    private lateinit var repository: PhotoRepository

    private lateinit var titleView: TextView
    private lateinit var segmentRow: LinearLayout
    private lateinit var albumBar: LinearLayout
    private lateinit var albumBarText: TextView
    private lateinit var searchBar: LinearLayout
    private lateinit var searchInput: EditText
    private lateinit var selectionBar: LinearLayout
    private lateinit var selectionCount: TextView
    private lateinit var listView: ListView
    private lateinit var emptyView: LinearLayout
    private lateinit var emptyTitle: TextView
    private lateinit var emptyBody: TextView
    private lateinit var grantButton: Button
    private lateinit var tabLibrary: Button
    private lateinit var tabAlbums: Button
    private lateinit var tabSearch: Button
    private lateinit var segYears: Button
    private lateinit var segMonths: Button
    private lateinit var segAll: Button

    private enum class Tab { LIBRARY, ALBUMS, SEARCH }
    private enum class Segment { YEARS, MONTHS, ALL }

    private var tab = Tab.LIBRARY
    private var segment = Segment.ALL
    private var albumKind: AlbumKind? = null
    private var filterYear: String? = null
    private var filterMonth: String? = null
    private var searchQuery = ""

    private var densityScale = 1f
    private val pinchDetector by lazy {
        ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                densityScale *= detector.scaleFactor
                when {
                    densityScale > 1.30f && cols < MAX_COLS -> { cols++; densityScale = 1f; rebuildRows() }
                    densityScale < 0.72f && cols > MIN_COLS -> { cols--; densityScale = 1f; rebuildRows() }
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

    private var selectionMode = false
    private val selectedUris = LinkedHashSet<String>()

    private val isNight: Boolean
        get() = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
    private val fgColor: Int get() = if (isNight) Color.WHITE else Color.rgb(0x1C, 0x1C, 0x1E)
    private val subColor: Int get() = if (isNight) Color.LTGRAY else Color.GRAY
    private val barColor: Int get() = if (isNight) 0xFF1C1C1E.toInt() else 0xFFF2F2F7.toInt()
    private val accentColor: Int = 0xFF007AFF.toInt()
    private val placeholderColor: Int get() = if (isNight) Color.DKGRAY else Color.LTGRAY

    private sealed class Row {
        data class Header(val text: String) : Row()
        data class PhotoRow(val items: List<PhotoItem>) : Row()
        data class TileRow(val tiles: List<Tile>) : Row()
        data class AlbumRow(val kind: AlbumKind, val title: String, val count: Int, val rep: PhotoItem?) : Row()
    }

    private data class Tile(
        val label: String,
        val subLabel: String,
        val rep: PhotoItem?,
        val year: String?,
        val monthKey: String?,
    )

    private enum class AlbumKind { FAVORITES, RECENTS, HEIC, JPEG, PNG, SAVED, SCREENSHOTS }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        repository = PhotoRepository(applicationContext)
        thumbLoader = ThumbLoader(applicationContext, native)
        cols = if (resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE) 5 else 3
        buildUi()
        reloadItems()
    }

    override fun onResume() {
        super.onResume()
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
            setBackgroundColor(if (isNight) Color.BLACK else Color.WHITE)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }

        val titleBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(barColor)
            setPadding(dp(16), dp(10), dp(10), dp(10))
        }
        titleView = TextView(this).apply {
            text = getString(R.string.tab_library)
            setTextColor(fgColor)
            textSize = 22f
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            contentDescription = getString(R.string.tab_library)
        }
        val openButton = Button(this).apply {
            text = "+"
            textSize = 20f
            setTextColor(accentColor)
            contentDescription = getString(R.string.open_image)
            minimumWidth = dp(48)
            minimumHeight = dp(48)
            setBackgroundColor(Color.TRANSPARENT)
            setOnClickListener { openPicker() }
        }
        titleBar.addView(titleView)
        titleBar.addView(openButton)
        root.addView(titleBar)

        segmentRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(barColor)
            setPadding(dp(12), dp(4), dp(12), dp(8))
            gravity = Gravity.CENTER_HORIZONTAL
        }
        segYears = segmentButton(getString(R.string.seg_years)) { segment = Segment.YEARS; rebuildRows() }
        segMonths = segmentButton(getString(R.string.seg_months)) { segment = Segment.MONTHS; rebuildRows() }
        segAll = segmentButton(getString(R.string.seg_all)) { segment = Segment.ALL; rebuildRows() }
        segmentRow.addView(segYears)
        segmentRow.addView(segMonths)
        segmentRow.addView(segAll)
        root.addView(segmentRow)

        albumBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(barColor)
            setPadding(dp(16), dp(6), dp(10), dp(6))
            visibility = View.GONE
        }
        albumBarText = TextView(this).apply {
            setTextColor(accentColor)
            textSize = 15f
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        val clearFilter = Button(this).apply {
            text = getString(R.string.close)
            setTextColor(accentColor)
            contentDescription = getString(R.string.close)
            minimumHeight = dp(48)
            setBackgroundColor(Color.TRANSPARENT)
            setOnClickListener {
                albumKind = null; filterYear = null; filterMonth = null; rebuildRows()
            }
        }
        albumBar.addView(albumBarText)
        albumBar.addView(clearFilter)
        root.addView(albumBar)

        searchBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(barColor)
            setPadding(dp(12), dp(6), dp(12), dp(6))
            visibility = View.GONE
        }
        searchInput = EditText(this).apply {
            hint = getString(R.string.search_hint)
            contentDescription = getString(R.string.tab_search)
            setTextColor(fgColor)
            setHintTextColor(subColor)
            textSize = 16f
            minHeight = dp(48)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            addTextChangedListener(object : TextWatcher {
                override fun afterTextChanged(s: Editable?) {
                    searchQuery = s?.toString()?.trim().orEmpty()
                    rebuildRows()
                }
                override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
                override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
            })
        }
        searchBar.addView(searchInput)
        root.addView(searchBar)

        selectionBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(barColor)
            setPadding(dp(12), dp(4), dp(12), dp(4))
            visibility = View.GONE
        }
        selectionCount = TextView(this).apply {
            setTextColor(fgColor)
            textSize = 15f
            contentDescription = getString(R.string.sel_count, 0)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        selectionBar.addView(selectionCount)
        selectionBar.addView(selectionAction(getString(R.string.select_all), getString(R.string.select_all)) { selectAll() })
        selectionBar.addView(selectionAction(getString(R.string.favorite_add), getString(R.string.favorite_add)) { favoriteSelected() })
        selectionBar.addView(selectionAction(getString(R.string.share), getString(R.string.share)) { shareSelected() })
        selectionBar.addView(selectionAction(getString(R.string.delete), getString(R.string.delete)) { confirmDeleteSelected() })
        selectionBar.addView(selectionAction(getString(R.string.close), getString(R.string.close)) { exitSelection() })
        val selectionScroll = android.widget.HorizontalScrollView(this).apply { addView(selectionBar) }
        root.addView(selectionScroll)

        listView = ListView(this).apply {
            divider = null
            cacheColorHint = Color.TRANSPARENT
            contentDescription = getString(R.string.grid_density_description)
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_YES
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f,
            )
            adapter = RowAdapter()
            onItemClickListener = null // cell clicks are handled per-view in the adapter
            setOnTouchListener { _, event ->
                pinchDetector.onTouchEvent(event)
                if (event.actionMasked == MotionEvent.ACTION_DOWN) densityScale = 1f
                false
            }
        }
        root.addView(listView)

        emptyView = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(dp(32), dp(32), dp(32), dp(32))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f,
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
        grantButton = Button(this).apply {
            text = getString(R.string.grant_permission)
            contentDescription = getString(R.string.grant_permission)
            setTextColor(accentColor)
            minimumHeight = dp(48)
            setBackgroundColor(Color.TRANSPARENT)
            setOnClickListener { requestMediaPermission() }
        }
        val emptyOpen = Button(this).apply {
            text = getString(R.string.open_image)
            contentDescription = getString(R.string.open_image)
            setTextColor(accentColor)
            minimumHeight = dp(48)
            setBackgroundColor(Color.TRANSPARENT)
            setOnClickListener { openPicker() }
        }
        emptyView.addView(emptyTitle)
        emptyView.addView(emptyBody)
        emptyView.addView(grantButton)
        emptyView.addView(emptyOpen)
        root.addView(emptyView)

        val tabBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(barColor)
            setPadding(dp(8), dp(4), dp(8), dp(8))
        }
        tabLibrary = tabButton(getString(R.string.tab_library)) { switchTab(Tab.LIBRARY) }
        tabAlbums = tabButton(getString(R.string.tab_albums)) { switchTab(Tab.ALBUMS) }
        tabSearch = tabButton(getString(R.string.tab_search)) { switchTab(Tab.SEARCH) }
        tabBar.addView(tabLibrary)
        tabBar.addView(tabAlbums)
        tabBar.addView(tabSearch)
        root.addView(tabBar)

        setContentView(root)
        updateChrome()
    }

    private fun segmentButton(label: String, onClick: () -> Unit): Button = Button(this).apply {
        text = label
        contentDescription = label
        textSize = 14f
        minimumHeight = dp(44)
        setBackgroundColor(Color.TRANSPARENT)
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            marginEnd = dp(8)
        }
        setOnClickListener { onClick() }
    }

    private fun tabButton(label: String, onClick: () -> Unit): Button = Button(this).apply {
        text = label
        contentDescription = label
        textSize = 13f
        minimumHeight = dp(52)
        setBackgroundColor(Color.TRANSPARENT)
        layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        setOnClickListener { onClick() }
    }

    private fun selectionAction(label: String, description: String, onClick: () -> Unit): Button = Button(this).apply {
        text = label
        contentDescription = description
        textSize = 14f
        setTextColor(accentColor)
        minimumHeight = dp(48)
        setBackgroundColor(Color.TRANSPARENT)
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { marginEnd = dp(6) }
        setOnClickListener { onClick() }
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    private fun switchTab(newTab: Tab) {
        tab = newTab
        if (tab == Tab.ALBUMS) exitSelectionQuiet()
        rebuildRows()
    }

    // ------------------------------------------------------------------
    // Data loading

    private fun mediaPermission(): String =
        if (Build.VERSION.SDK_INT >= 33) Manifest.permission.READ_MEDIA_IMAGES
        else Manifest.permission.READ_EXTERNAL_STORAGE

    private fun hasMediaPermission(): Boolean =
        checkSelfPermission(mediaPermission()) == PackageManager.PERMISSION_GRANTED

    private fun requestMediaPermission() {
        requestPermissions(arrayOf(mediaPermission()), REQUEST_MEDIA_PERMISSION)
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_MEDIA_PERMISSION) reloadItems()
    }

    private fun reloadItems() {
        if (!::repository.isInitialized) return
        val granted = hasMediaPermission()
        loadExecutor.execute {
            val loaded = try {
                repository.loadItems(granted)
            } catch (_: Exception) {
                emptyList()
            }
            val favs = repository.favoriteUris()
            runOnUiThread {
                allItems = loaded
                favorites = favs
                rebuildRows()
            }
        }
    }

    // ------------------------------------------------------------------
    // Row building

    private fun albumTitle(kind: AlbumKind): String = getString(
        when (kind) {
            AlbumKind.FAVORITES -> R.string.album_favorites
            AlbumKind.RECENTS -> R.string.album_recents
            AlbumKind.HEIC -> R.string.album_heic
            AlbumKind.JPEG -> R.string.album_jpeg
            AlbumKind.PNG -> R.string.album_png
            AlbumKind.SAVED -> R.string.album_saved
            AlbumKind.SCREENSHOTS -> R.string.album_screenshots
        },
    )

    private fun albumMatches(kind: AlbumKind, item: PhotoItem): Boolean = when (kind) {
        AlbumKind.FAVORITES -> item.uri.toString() in favorites
        AlbumKind.RECENTS -> item.dateMs >= System.currentTimeMillis() - 30L * 24 * 3600 * 1000 ||
            item.uri.toString() in repository.recentUris().map { it.toString() }.toSet()
        AlbumKind.HEIC -> item.kind() == PhotoKind.HEIC
        AlbumKind.JPEG -> item.kind() == PhotoKind.JPEG
        AlbumKind.PNG -> item.kind() == PhotoKind.PNG
        AlbumKind.SAVED -> item.bucket.equals("OpenCodecs", ignoreCase = true) ||
            (item.uri.path?.contains("OpenCodecs") == true)
        AlbumKind.SCREENSHOTS -> item.bucket.equals("Screenshots", ignoreCase = true)
    }

    private fun filteredBase(): List<PhotoItem> {
        var list = allItems
        albumKind?.let { kind -> list = list.filter { albumMatches(kind, it) } }
        if (tab == Tab.SEARCH && searchQuery.isNotBlank()) {
            val q = searchQuery.lowercase()
            list = list.filter {
                it.name.lowercase().contains(q) || monthLabelOf(it.dateMs).lowercase().contains(q)
            }
        }
        return list
    }

    private fun rebuildRows() {
        if (!::listView.isInitialized) return
        val built = mutableListOf<Row>()
        currentList = emptyList()
        when (tab) {
            Tab.ALBUMS -> {
                for (kind in AlbumKind.entries) {
                    val items = allItems.filter { albumMatches(kind, it) }
                    built.add(Row.AlbumRow(kind, albumTitle(kind), items.size, items.firstOrNull()))
                }
            }
            Tab.LIBRARY, Tab.SEARCH -> {
                var base = filteredBase()
                when (segment) {
                    Segment.YEARS -> {
                        val byYear = base.groupBy { yearLabelOf(it.dateMs) }
                        val sortedYears = byYear.keys.sortedDescending()
                        val tiles = sortedYears.map { year ->
                            val items = byYear.getValue(year)
                            Tile(year, getString(R.string.photos_count, items.size), items.firstOrNull(), year, null)
                        }
                        built.addAll(tiles.chunked(2).map { Row.TileRow(it) })
                    }
                    Segment.MONTHS -> {
                        filterYear?.let { y -> base = base.filter { yearLabelOf(it.dateMs) == y } }
                        val byMonth = base.groupBy { monthKeyOf(it.dateMs) }
                        val sortedKeys = byMonth.keys.sortedDescending()
                        val tiles = sortedKeys.map { key ->
                            val items = byMonth.getValue(key)
                            Tile(monthLabelOf(items.first().dateMs), getString(R.string.photos_count, items.size), items.firstOrNull(), null, key)
                        }
                        built.addAll(tiles.chunked(2).map { Row.TileRow(it) })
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
        rows = built
        (listView.adapter as? RowAdapter)?.notifyDataSetChanged()
        updateChrome()
        updateEmptyState()
    }

    private fun updateChrome() {
        titleView.text = when (tab) {
            Tab.LIBRARY -> albumKind?.let { albumTitle(it) } ?: getString(R.string.tab_library)
            Tab.ALBUMS -> getString(R.string.tab_albums)
            Tab.SEARCH -> getString(R.string.tab_search)
        }
        segmentRow.visibility = if (tab == Tab.LIBRARY) View.VISIBLE else View.GONE
        searchBar.visibility = if (tab == Tab.SEARCH) View.VISIBLE else View.GONE
        if (::segYears.isInitialized) {
            val pairs = listOf(segYears to Segment.YEARS, segMonths to Segment.MONTHS, segAll to Segment.ALL)
            for ((button, seg) in pairs) {
                val selected = segment == seg && tab == Tab.LIBRARY
                button.setTextColor(if (selected) Color.WHITE else accentColor)
                button.setBackgroundColor(if (selected) accentColor else Color.TRANSPARENT)
            }
        }
        if (::tabLibrary.isInitialized) {
            for ((button, t) in listOf(tabLibrary to Tab.LIBRARY, tabAlbums to Tab.ALBUMS, tabSearch to Tab.SEARCH)) {
                button.setTextColor(if (tab == t) accentColor else subColor)
            }
        }
        val filterText = buildString {
            albumKind?.let { append(albumTitle(it)) }
            filterMonth?.let { key ->
                if (isNotEmpty()) append(" · ")
                val parsed = runCatching {
                    java.text.SimpleDateFormat("yyyy-MM", java.util.Locale.US).parse(key)
                }.getOrNull()
                append(if (parsed != null) monthLabelOf(parsed.time) else key)
            }
            filterYear?.let { if (isNotEmpty()) append(" · "); append(it) }
        }
        if (::albumBar.isInitialized) {
            albumBar.visibility = if (filterText.isNotBlank()) View.VISIBLE else View.GONE
            albumBarText.text = filterText
        }
        if (::selectionBar.isInitialized) {
            selectionBar.visibility = if (selectionMode) View.VISIBLE else View.GONE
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
                is Row.AlbumRow -> albumRowView(row, convertView)
            }
        }

        private fun headerView(row: Row.Header, convertView: View?): View {
            val view = (convertView as? TextView)?.takeIf { it.tag == "header" }
                ?: TextView(this@GalleryActivity).apply {
                    tag = "header"
                    setTextColor(fgColor)
                    textSize = 16f
                    setTypeface(typeface, android.graphics.Typeface.BOLD)
                    setPadding(dp(16), dp(14), dp(16), dp(6))
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    )
                }
            view.text = row.text
            return view
        }

        private fun photoRowView(row: Row.PhotoRow, convertView: View?): View {
            val kind = "photo"
            val rowView = (convertView as? LinearLayout)?.takeIf { it.tag == kind }
                ?: LinearLayout(this@GalleryActivity).apply {
                    tag = kind
                    orientation = LinearLayout.HORIZONTAL
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    )
                }
            rowView.removeAllViews()
            val cellPx = (resources.displayMetrics.widthPixels / cols).coerceAtLeast(dp(48))
            for (item in row.items) {
                val cell = FrameLayout(this@GalleryActivity).apply {
                    layoutParams = LinearLayout.LayoutParams(0, cellPx, 1f)
                    setBackgroundColor(placeholderColor)
                }
                val image = ImageView(this@GalleryActivity).apply {
                    layoutParams = FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
                    )
                    scaleType = ImageView.ScaleType.CENTER_CROP
                    contentDescription = getString(R.string.photo_cell_description, item.name)
                }
                cell.addView(image)
                thumbLoader.into(image, item)

                val favBadge = TextView(this@GalleryActivity).apply {
                    text = "♥"
                    setTextColor(0xFFFF3B30.toInt())
                    textSize = 13f
                    setPadding(dp(5), dp(2), dp(5), dp(2))
                    layoutParams = FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                        Gravity.TOP or Gravity.START,
                    ).apply { setMargins(dp(3), dp(3), 0, 0) }
                    visibility = if (item.uri.toString() in favorites) View.VISIBLE else View.GONE
                    contentDescription = getString(R.string.favorite_add)
                }
                cell.addView(favBadge)

                val checkBadge = TextView(this@GalleryActivity).apply {
                    text = "✓"
                    setTextColor(Color.WHITE)
                    textSize = 14f
                    setTypeface(typeface, android.graphics.Typeface.BOLD)
                    setPadding(dp(6), dp(2), dp(6), dp(2))
                    setBackgroundColor(accentColor)
                    layoutParams = FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                        Gravity.TOP or Gravity.END,
                    ).apply { setMargins(0, dp(3), dp(3), 0) }
                    val selected = item.uri.toString() in selectedUris
                    visibility = if (selectionMode && selected) View.VISIBLE else View.GONE
                    contentDescription = getString(R.string.selected_description)
                }
                cell.addView(checkBadge)

                cell.setOnClickListener {
                    if (selectionMode) toggleSelect(item) else openPhoto(item)
                }
                cell.setOnLongClickListener {
                    if (!selectionMode) enterSelection(item)
                    true
                }
                rowView.addView(cell)
            }
            // Pad a short final row so cells keep equal width.
            repeat(cols - row.items.size.coerceAtMost(cols)) {
                rowView.addView(View(this@GalleryActivity).apply {
                    layoutParams = LinearLayout.LayoutParams(0, cellPx, 1f)
                })
            }
            return rowView
        }

        private fun tileRowView(row: Row.TileRow, convertView: View?): View {
            val kind = "tile"
            val rowView = (convertView as? LinearLayout)?.takeIf { it.tag == kind }
                ?: LinearLayout(this@GalleryActivity).apply {
                    tag = kind
                    orientation = LinearLayout.HORIZONTAL
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                    )
                }
            rowView.removeAllViews()
            for (tile in row.tiles) {
                val cell = LinearLayout(this@GalleryActivity).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(3), dp(3), dp(3), dp(8))
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                }
                val image = ImageView(this@GalleryActivity).apply {
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, dp(150),
                    )
                    scaleType = ImageView.ScaleType.CENTER_CROP
                    setBackgroundColor(placeholderColor)
                    contentDescription = getString(R.string.photo_cell_description, tile.label)
                }
                cell.addView(image)
                tile.rep?.let { thumbLoader.into(image, it) }
                val label = TextView(this@GalleryActivity).apply {
                    text = tile.label
                    setTextColor(fgColor)
                    textSize = 16f
                    setTypeface(typeface, android.graphics.Typeface.BOLD)
                    setPadding(dp(4), dp(6), 0, 0)
                }
                val sub = TextView(this@GalleryActivity).apply {
                    text = tile.subLabel
                    setTextColor(subColor)
                    textSize = 13f
                    setPadding(dp(4), 0, 0, 0)
                }
                cell.addView(label)
                cell.addView(sub)
                cell.contentDescription = getString(R.string.album_open_description, tile.label)
                cell.setOnClickListener { onTileTap(tile) }
                rowView.addView(cell)
            }
            repeat(2 - row.tiles.size.coerceAtMost(2)) {
                rowView.addView(View(this@GalleryActivity).apply {
                    layoutParams = LinearLayout.LayoutParams(0, 1, 1f)
                })
            }
            return rowView
        }

        private fun albumRowView(row: Row.AlbumRow, convertView: View?): View {
            val kind = "album"
            val view = (convertView as? LinearLayout)?.takeIf { it.tag == kind }
                ?: LinearLayout(this@GalleryActivity).apply {
                    tag = kind
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(dp(16), dp(10), dp(16), dp(10))
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, dp(84),
                    )
                }
            view.removeAllViews()
            val image = ImageView(this@GalleryActivity).apply {
                layoutParams = LinearLayout.LayoutParams(dp(56), dp(56))
                scaleType = ImageView.ScaleType.CENTER_CROP
                setBackgroundColor(placeholderColor)
                contentDescription = getString(R.string.album_open_description, row.title)
            }
            view.addView(image)
            row.rep?.let { thumbLoader.into(image, it) }
            val texts = LinearLayout(this@GalleryActivity).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginStart = dp(14)
                }
            }
            texts.addView(TextView(this@GalleryActivity).apply {
                text = row.title
                setTextColor(fgColor)
                textSize = 17f
            })
            texts.addView(TextView(this@GalleryActivity).apply {
                text = getString(R.string.photos_count, row.count)
                setTextColor(subColor)
                textSize = 13f
            })
            view.addView(texts)
            view.addView(TextView(this@GalleryActivity).apply {
                text = "›"
                setTextColor(subColor)
                textSize = 26f
            })
            view.contentDescription = getString(R.string.album_open_description, row.title)
            view.setOnClickListener {
                albumKind = row.kind
                filterYear = null; filterMonth = null
                segment = Segment.ALL
                tab = Tab.LIBRARY
                rebuildRows()
                listView.post { listView.setSelection(0) }
            }
            return view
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
                filterYear = tile.year
                segment = Segment.ALL
            }
            Segment.ALL -> Unit
        }
        rebuildRows()
        listView.post { listView.setSelection(0) }
    }

    private fun openPhoto(item: PhotoItem) {
        val index = currentList.indexOfFirst { it.uri == item.uri }
        if (index < 0) return
        val intent = Intent(this, ViewerActivity::class.java).apply {
            putExtra(ViewerActivity.EXTRA_URIS, ArrayList(currentList.map { it.uri.toString() }))
            putExtra(ViewerActivity.EXTRA_INDEX, index)
        }
        startActivity(intent)
    }

    // ------------------------------------------------------------------
    // Selection mode

    private fun enterSelection(item: PhotoItem) {
        selectionMode = true
        selectedUris.clear()
        selectedUris.add(item.uri.toString())
        rebuildRows()
    }

    private fun exitSelectionQuiet() {
        selectionMode = false
        selectedUris.clear()
        if (::selectionBar.isInitialized) selectionBar.visibility = View.GONE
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

    private fun selectAll() {
        selectedUris.clear()
        currentList.mapTo(selectedUris) { it.uri.toString() }
        rebuildRows()
    }

    private fun favoriteSelected() {
        for (key in selectedUris) {
            runCatching { Uri.parse(key) }.getOrNull()?.let { repository.setFavorite(it, true) }
        }
        favorites = repository.favoriteUris()
        Toast.makeText(this, getString(R.string.album_favorites), Toast.LENGTH_SHORT).show()
        rebuildRows()
    }

    private fun shareSelected() {
        if (selectedUris.isEmpty()) return
        val uris = ArrayList(selectedUris.mapNotNull { runCatching { Uri.parse(it) }.getOrNull() })
        if (uris.isEmpty()) return
        val intent = Intent(Intent.ACTION_SEND_MULTIPLE).apply {
            type = "image/*"
            putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(intent, getString(R.string.share)))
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

    private fun deleteSelected() {
        val uris = selectedUris.mapNotNull { runCatching { Uri.parse(it) }.getOrNull() }
        if (uris.isEmpty()) return
        val allMedia = uris.all { repository.isMediaStoreUri(it) }
        if (Build.VERSION.SDK_INT >= 30 && allMedia) {
            try {
                val request = MediaStore.createDeleteRequest(contentResolver, uris)
                @Suppress("DEPRECATION")
                startIntentSenderForResult(request.intentSender, REQUEST_DELETE_MEDIA, null, 0, 0, 0, null)
                exitSelection()
                return
            } catch (_: Exception) {
                // Fall through to direct deletes below.
            }
        }
        loadExecutor.execute {
            var ok = 0
            for (uri in uris) if (repository.deleteDirect(uri)) ok++
            val success = ok == uris.size
            runOnUiThread {
                Toast.makeText(
                    this,
                    getString(if (success) R.string.delete_done else R.string.delete_failed),
                    Toast.LENGTH_LONG,
                ).show()
                exitSelection()
                reloadItems()
            }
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
                    "image/jpeg", "image/png", "image/webp", "image/*",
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
                val intent = Intent(this, ViewerActivity::class.java).apply {
                    putExtra(ViewerActivity.EXTRA_URIS, ArrayList(uris.map { it.toString() }))
                    putExtra(ViewerActivity.EXTRA_INDEX, 0)
                }
                startActivity(intent)
            }
            REQUEST_DELETE_MEDIA -> reloadItems()
        }
    }

    private companion object {
        const val REQUEST_OPEN_DOCUMENT = 1001
        const val REQUEST_MEDIA_PERMISSION = 2001
        const val REQUEST_DELETE_MEDIA = 3001
        const val MIN_COLS = 2
        const val MAX_COLS = 6
    }
}
