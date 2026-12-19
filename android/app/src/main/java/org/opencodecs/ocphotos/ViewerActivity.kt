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
import org.opencodecs.ocphotos.editor.EditEngine
import org.opencodecs.ocphotos.editor.EditTool
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import kotlin.math.abs
import kotlin.math.max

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
 * wallpaper, slideshow).  HEIC/AVIF decode via oc-heif JNI;
 * JPEG/PNG/WebP/GIF via BitmapFactory (see [ImageDecoder]).
 */
class ViewerActivity : Activity() {

    private val native = HeicNative()
    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private lateinit var repository: PhotoRepository
    private lateinit var thumbLoader: ThumbLoader

    private lateinit var rootView: FrameLayout
    private lateinit var pager: PagerLayout
    private lateinit var topBar: LinearLayout
    private lateinit var bottomBar: LinearLayout
    private lateinit var locationView: TextView
    private lateinit var dateView: TextView
    private lateinit var statusView: TextView
    private lateinit var infoPanel: LinearLayout
    private lateinit var infoText: TextView
    private lateinit var favoriteButton: FrameLayout
    private lateinit var editButton: FrameLayout
    /** URI the top bar's location line currently belongs to. */
    private var lastLocationKey: String? = null

    // Edit toolbox state.
    private var editPanelOpen = false
    private var editSource: Bitmap? = null
    private var editPreviewBitmap: Bitmap? = null
    private var editPanel: LinearLayout? = null
    private lateinit var valueSlider: SeekBar
    private lateinit var valueLabel: TextView
    private var editTool = EditTool.EXPOSURE
    private val editValues = LinkedHashMap<EditTool, Float>()
    private var editGeneration = 0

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
        executor.shutdownNow()
        if (::thumbLoader.isInitialized) thumbLoader.shutdown()
        // Release the toolbox's preview; the source belongs to pageBitmaps.
        editPreviewBitmap?.let { if (it !== editSource && it !in protectedBitmaps) it.recycle() }
        editPreviewBitmap = null
        editSource?.let { protectedBitmaps.remove(it) }
        editSource = null
        for ((_, bmp) in pageBitmaps) if (bmp !in protectedBitmaps) bmp.recycle()
        pageBitmaps.clear()
        super.onDestroy()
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

        // iOS 27 top bar: back in its own glass on the left, the date
        // (location above it when known) in the middle, more in its own
        // glass on the right.
        topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val topWrapper = FrameLayout(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP,
            )
            setPadding(dp(12), dp(8), dp(12), 0)
            addView(topBar, FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            ))
        }
        Ui.padForBars(topWrapper, padTop = true)
        val backButton = FrameLayout(this).apply {
            contentDescription = getString(R.string.back)
            minimumWidth = dp(34)
            minimumHeight = dp(32)
            setOnClickListener { finish() }
            addView(GlyphView(this@ViewerActivity, Glyphs.CHEVRON_RIGHT).apply {
                color = Ui.text(this@ViewerActivity)
                rotation = 180f
                layoutParams = FrameLayout.LayoutParams(dp(21), dp(21), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
        }
        topBar.addView(glassCapsule(backButton))
        val titles = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(dp(10), 0, dp(10), 0)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        locationView = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 12f
            gravity = Gravity.CENTER
            setShadowLayer(4f, 0f, 1f, 0x99000000.toInt())
            visibility = View.GONE
        }
        dateView = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 13f
            gravity = Gravity.CENTER
            setShadowLayer(4f, 0f, 1f, 0x99000000.toInt())
        }
        titles.addView(locationView)
        titles.addView(dateView)
        topBar.addView(titles)
        topBar.addView(glassCapsule(FrameLayout(this).apply {
            contentDescription = getString(R.string.more)
            minimumWidth = dp(34)
            minimumHeight = dp(32)
            addView(GlyphView(this@ViewerActivity, Glyphs.MORE).apply {
                color = Ui.text(this@ViewerActivity)
                layoutParams = FrameLayout.LayoutParams(dp(21), dp(21), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
            setOnClickListener { showMoreMenu() }
        }))
        rootView.addView(topWrapper)

        infoPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Ui.glass(this@ViewerActivity, 18f)
            setPadding(dp(18), dp(12), dp(18), dp(12))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM,
            ).apply { bottomMargin = dp(116) }
            visibility = View.GONE
        }
        infoText = TextView(this).apply {
            setTextColor(Ui.text(this@ViewerActivity)); textSize = 14f
            contentDescription = getString(R.string.info_description)
        }
        val infoClose = Button(this).apply {
            text = getString(R.string.close)
            contentDescription = getString(R.string.close)
            setTextColor(Ui.accent)
            minimumHeight = dp(48)
            setBackgroundColor(Color.TRANSPARENT)
            setOnClickListener { infoPanel.visibility = View.GONE }
        }
        infoPanel.addView(infoText)
        infoPanel.addView(infoClose)
        rootView.addView(infoPanel)

        // iOS 27 bottom bar: share alone on the left, favourite/info/edit
        // together in the middle, delete alone on the right, each group in
        // its own glass capsule.
        val bottomRow = FrameLayout(this).apply {
            // Keep the floating capsules clear of the screen edges.
            setPadding(dp(12), 0, dp(12), 0)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        val leftParams = { side: Int ->
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.CENTER_VERTICAL or side,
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
            glassCapsule(toolbarButton(Glyphs.SHARE, getString(R.string.share)) { showShareDialog() }),
            leftParams(Gravity.START),
        )
        bottomRow.addView(glassCapsule(middleRow), leftParams(Gravity.CENTER_HORIZONTAL))
        bottomRow.addView(
            glassCapsule(toolbarButton(Glyphs.TRASH, getString(R.string.delete)) { confirmDeleteCurrent() }),
            leftParams(Gravity.END),
        )
        bottomBar = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL,
            ).apply { bottomMargin = dp(12) }
            addView(bottomRow)
        }
        val bottomWrapper = FrameLayout(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM,
            )
            addView(bottomBar)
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
    }

    /** One floating glass capsule around an action group. */
    private fun glassCapsule(content: View): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            background = Ui.glass(this@ViewerActivity, 18f)
            // iOS 27 Liquid Glass hugs the glyph: 1dp hairline only.
            setPadding(dp(1), dp(1), dp(1), dp(1))
            addView(content)
        }

    /** Round glass icon button used in the viewer's floating capsule. */
    private fun toolbarButton(glyph: Int, description: String, onClick: () -> Unit): FrameLayout =
        FrameLayout(this).apply {
            contentDescription = description
            // Tight iOS control: ~34dp button with a ~21dp glyph, so the
            // glass sits close around the icon instead of floating in space.
            minimumWidth = dp(34)
            minimumHeight = dp(32)
            layoutParams = LinearLayout.LayoutParams(dp(34), dp(32))
            addView(GlyphView(this@ViewerActivity, glyph).apply {
                tag = "glyph"
                color = Ui.text(this@ViewerActivity)
                layoutParams = FrameLayout.LayoutParams(dp(21), dp(21), Gravity.CENTER)
            })
            Ui.pressFeedback(this)
            setOnClickListener { onClick() }
        }

    private fun dp(value: Int): Int = Ui.dp(this, value)

    override fun onBackPressed() {
        when {
            editPanelOpen -> closeEditPanel(apply = false)
            else -> super.onBackPressed()
        }
    }

    private fun toggleChrome() {
        chromeVisible = !chromeVisible
        if (chromeVisible) {
            topBar.visibility = View.VISIBLE
            bottomBar.visibility = View.VISIBLE
        }
        val tv = if (chromeVisible) 0f else -dp(36).toFloat()
        val bv = if (chromeVisible) 0f else dp(36).toFloat()
        topBar.animate().alpha(if (chromeVisible) 1f else 0f)
            .translationY(tv).setDuration(220).setInterpolator(Ui.ease())
            .withEndAction { if (!chromeVisible) topBar.visibility = View.GONE }.start()
        bottomBar.animate().alpha(if (chromeVisible) 1f else 0f)
            .translationY(bv).setDuration(220).setInterpolator(Ui.ease())
            .withEndAction { if (!chromeVisible) bottomBar.visibility = View.GONE }.start()
        if (!chromeVisible) infoPanel.visibility = View.GONE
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
        val video = android.widget.VideoView(this).apply {
            tag = "video"
            visibility = View.GONE
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.CENTER,
            )
            setMediaController(android.widget.MediaController(this@ViewerActivity).apply {
                setAnchorView(this@ViewerActivity.rootView)
            })
            setOnPreparedListener { mp ->
                mp.isLooping = true
                start()
            }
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
            addView(video)
            addView(progress)
            addView(error)
        }
        pageHolders[position] = PageHolder(root, zoom, progress, error)
        if (item?.isVideo == true) {
            // Videos play in place, framed by the same chrome; no bitmap
            // decode or zoom applies to them.
            zoom.visibility = View.GONE
            video.visibility = View.VISIBLE
            video.setVideoURI(item.uri)
            if (position == pager.currentItem) video.start()
        } else {
            loadPage(position)
        }
        return root
    }

    private fun destroyPageView(position: Int, root: FrameLayout) {
        val holder = pageHolders.remove(position)
        holder?.zoom?.setPhoto(null)
        (root.findViewWithTag<android.widget.VideoView>("video"))?.let {
            it.stopPlayback()
        }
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
        if (editPanelOpen) closeEditPanel(apply = false)
        // Only the visible video keeps playing; neighbours stay paused.
        for ((pos, holder) in pageHolders) {
            val video = holder.root.findViewWithTag<android.widget.VideoView>("video") ?: continue
            if (pos == position) {
                if (items.getOrNull(pos)?.isVideo == true && !video.isPlaying) video.start()
            } else if (video.isPlaying) {
                video.pause()
            }
        }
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
            heart.color = if (fav) Ui.favorite else Ui.text(this)
            heart.filled = fav
        }
        favoriteButton.contentDescription =
            getString(if (fav) R.string.favorite_remove else R.string.favorite_add)
        val hasPhoto = currentBitmap() != null || currentItem()?.isVideo == true
        favoriteButton.isEnabled = hasPhoto
        editButton.isEnabled = item.isVideo.not()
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
     * Edit: opens the toolbox (adjustments, filters, transform) over the
     * current photo.  The preview re-renders on the worker executor and
     * Done keeps the result in the viewer (Save copy publishes it).
     * Videos have no bitmap to edit.
     */
    private fun editCurrent() {
        val item = currentItem() ?: return
        if (item.isVideo) {
            Toast.makeText(this, getString(R.string.edit_video_unsupported), Toast.LENGTH_SHORT).show()
            return
        }
        val bitmap = currentBitmap() ?: return
        if (editPanelOpen) return
        editPanelOpen = true
        editSource = bitmap
        // Keep the source alive while the toolbox is open (a page reload
        // must not recycle the bitmap the preview renders from).
        protectedBitmaps.add(bitmap)
        // iOS: the toolbox replaces the bottom bar while editing.
        bottomBar.visibility = View.GONE
        editValues.clear()
        editTool = EditTool.EXPOSURE
        editValues[editTool] = editTool.defaultValue

        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Ui.glass(this@ViewerActivity, 22f)
            setPadding(dp(8), dp(6), dp(8), dp(6))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM,
            ).apply { bottomMargin = dp(8) }
        }
        // Tool tabs.
        val toolStrip = HorizontalScrollView(this).apply { isHorizontalScrollBarEnabled = false }
        val toolRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        toolStrip.addView(toolRow)
        val toolButtons = mutableMapOf<EditTool, TextView>()
        for (tool in EditTool.values()) {
            val button = TextView(this).apply {
                text = tool.label
                textSize = 13f
                gravity = Gravity.CENTER
                setPadding(dp(12), dp(8), dp(12), dp(8))
                setTextColor(Ui.subtext(this@ViewerActivity))
                setOnClickListener {
                    editTool = tool
                    if (!editValues.containsKey(tool)) editValues[tool] = tool.defaultValue
                    syncToolButtons(toolButtons)
                    syncEditSlider(valueSlider, valueLabel, tool)
                }
            }
            toolButtons[tool] = button
            toolRow.addView(button)
        }
        panel.addView(toolStrip)

        // Value slider + readout.
        valueLabel = TextView(this).apply {
            textSize = 13f
            gravity = Gravity.CENTER
            setTextColor(Ui.text(this@ViewerActivity))
        }
        valueSlider = SeekBar(this).apply {
            max = 1000
            contentDescription = editTool.label
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                    if (!fromUser) return
                    val tool = editTool
                    val value = tool.min + (tool.max - tool.min) * (progress / 1000f)
                    val snapped = if (tool.isDiscrete) Math.round(value).toFloat() else value
                    editValues[tool] = snapped
                    valueLabel.text = tool.valueLabel(snapped)
                    scheduleEditPreview()
                }
                override fun onStartTrackingTouch(sb: SeekBar?) = Unit
                override fun onStopTrackingTouch(sb: SeekBar?) {
                    // Commit the preview once the finger lifts.
                    scheduleEditPreview(immediate = true)
                }
            })
        }
        panel.addView(valueLabel)
        panel.addView(valueSlider)
        syncToolButtons(toolButtons)
        syncEditSlider(valueSlider, valueLabel, editTool)

        // Done / Revert / Cancel.
        val actions = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(dp(4), dp(2), dp(4), dp(2))
        }
        actions.addView(editAction(getString(R.string.cancel)) { closeEditPanel(apply = false) })
        actions.addView(editAction(getString(R.string.revert)) {
            editValues.clear()
            editValues[editTool] = editTool.defaultValue
            syncEditSlider(valueSlider, valueLabel, editTool)
            scheduleEditPreview(immediate = true)
        })
        actions.addView(editAction(getString(R.string.done)) { closeEditPanel(apply = true) })
        panel.addView(actions)

        editPanel = panel
        rootView.addView(panel)
        scheduleEditPreview(immediate = true)
    }

    private fun editAction(label: String, onClick: () -> Unit): TextView = TextView(this).apply {
        text = label
        textSize = 14f
        gravity = Gravity.CENTER
        setTextColor(Ui.accent)
        setPadding(dp(16), dp(10), dp(16), dp(10))
        layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        setOnClickListener { onClick() }
    }

    private fun syncToolButtons(buttons: Map<EditTool, TextView>) {
        for ((tool, button) in buttons) {
            val selected = tool == editTool
            button.setTextColor(if (selected) Ui.accent else Ui.subtext(this))
            button.typeface = if (selected) android.graphics.Typeface.DEFAULT_BOLD else android.graphics.Typeface.DEFAULT
        }
    }

    private fun syncEditSlider(slider: SeekBar, label: TextView, tool: EditTool) {
        val value = editValues[tool] ?: tool.defaultValue
        slider.contentDescription = tool.label
        slider.progress = ((value - tool.min) / (tool.max - tool.min) * 1000f).toInt().coerceIn(0, 1000)
        label.text = tool.valueLabel(value)
    }

    private var editPreviewPending: Runnable? = null

    /** Coalesces slider drags into one background render. */
    private fun scheduleEditPreview(immediate: Boolean = false) {
        editPreviewPending?.let { mainHandler.removeCallbacks(it) }
        val run = Runnable { renderEditPreview() }
        editPreviewPending = run
        mainHandler.postDelayed(run, if (immediate) 0L else 120L)
    }

    private fun renderEditPreview() {
        val source = editSource ?: return
        val holder = pageHolders[pager.currentItem] ?: return
        val values = LinkedHashMap(editValues)
        val gen = ++editGeneration
        runOnExecutor {
            val rendered = if (EditEngine.isNeutral(values)) null else EditEngine.render(source, values)
            runOnUiThread {
                // A newer slider position superseded this render.
                if (gen != editGeneration || !editPanelOpen || isDestroyed) {
                    if (rendered != null && rendered !== source) rendered.recycle()
                    return@runOnUiThread
                }
                val preview = editPreviewBitmap
                holder.zoom.setPhoto(rendered ?: source)
                editPreviewBitmap = rendered
                if (preview != null && preview !== rendered && preview !== source) preview.recycle()
            }
        }
    }

    private fun closeEditPanel(apply: Boolean) {
        if (!editPanelOpen) return
        editPanelOpen = false
        editGeneration++
        editPreviewPending?.let { mainHandler.removeCallbacks(it) }
        editPreviewPending = null
        val holder = pageHolders[pager.currentItem]
        val preview = editPreviewBitmap
        val source = editSource
        if (source != null) protectedBitmaps.remove(source)
        if (apply && preview != null && preview !== editSource) {
            val position = pager.currentItem
            val old = pageBitmaps[position]
            pageBitmaps[position] = preview
            pageInfos.remove(position)
            editPreviewBitmap = null
            if (old != null && old !== preview && old !in protectedBitmaps) old.recycle()
            holder?.zoom?.setPhoto(preview)
            Toast.makeText(this, getString(R.string.edit_applied_hint), Toast.LENGTH_LONG).show()
        } else {
            holder?.zoom?.setPhoto(editSource)
            if (preview != null && preview !== editSource) preview.recycle()
            editPreviewBitmap = null
        }
        editSource = null
        // Restore the bottom bar unless the chrome is hidden.
        bottomBar.visibility = if (chromeVisible) View.VISIBLE else View.GONE
        (editPanel?.parent as? ViewGroup)?.removeView(editPanel)
        editPanel = null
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

    private fun showShareDialog() {
        val item = currentItem()
        if (item?.isVideo == true) {
            // Videos share as-is; there is no bitmap to re-encode.
            startActivity(
                Intent.createChooser(
                    Intent(Intent.ACTION_SEND).apply {
                        type = item.mime.ifBlank { "video/*" }
                        putExtra(Intent.EXTRA_STREAM, item.uri)
                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    },
                    getString(R.string.share),
                ),
            )
            return
        }
        val bitmap = currentBitmap() ?: return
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

    private fun shareAs(bitmap: Bitmap, format: Bitmap.CompressFormat, quality: Int, extension: String, mime: String) {
        protectedBitmaps.add(bitmap)
        runOnExecutor {
            var uri: Uri? = null
            try {
                val dir = ShareCacheProvider.sharedDir(this)
                // Unique name: a fixed shared.png would overwrite a previous
                // share a receiver may still be reading (review L16).
                val file = File(dir, "shared-${System.currentTimeMillis()}.$extension")
                FileOutputStream(file).use { out -> check(bitmap.compress(format, quality, out)) }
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
                written = bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            } ?: throw IllegalStateException("MediaStore output stream unavailable")
            if (!written) throw IllegalStateException("PNG compression failed")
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
        FileOutputStream(file).use { out -> check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) }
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
    }
}
