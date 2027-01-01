package org.opencodecs.ocphotos

import android.content.ComponentCallbacks2
import android.content.Context
import android.content.res.Configuration
import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import android.util.LruCache
import android.widget.ImageView
import java.io.File
import java.io.FileOutputStream
import java.lang.ref.WeakReference
import java.security.MessageDigest
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException

/**
 * Thumbnails for the grid, the filmstrip and the share sheet: a few decoding
 * threads behind a cache in memory and one on disk, both filled by our own
 * codecs only.
 *
 * There is one loader for the whole app ([get]).  The viewer thus shows what the
 * grid has decoded at once, and opening a photo creates no threads or caches.
 *
 * The newest request is decoded first, as it is for what is on screen now, and
 * a request that nobody waits for any more is dropped before it is decoded: a
 * view that gets another item gives up the one before.
 *
 * To be called on the main thread; nothing is decoded there.
 */
class ThumbLoader private constructor(private val appContext: Context) {

    private class Waiter(val view: WeakReference<ImageView>?, val owner: Any?, val done: ((Bitmap) -> Unit)?)

    private class Request(val key: String, val item: PhotoItem, val size: Int) {
        val waiters = ArrayList<Waiter>(1)
        var started = false
    }

    private val lock = Any()

    /** Everything that is queued or being decoded, the newest last. */
    private val requests = LinkedHashMap<String, Request>()
    private val executor = Executors.newFixedThreadPool(WORKERS) { runnable ->
        Thread(runnable, "thumb-loader").apply {
            isDaemon = true
            priority = Thread.NORM_PRIORITY - 1
        }
    }
    private val mainHandler = Handler(Looper.getMainLooper())
    private val native = HeicNative()

    // Pixels are outside of the Java heap, whose size still says how much
    // memory the device has.
    private val memory: LruCache<String, Bitmap> = object : LruCache<String, Bitmap>(
        (Runtime.getRuntime().maxMemory() / 1024 / CACHE_FRACTION).toInt().coerceAtLeast(1024),
    ) {
        override fun sizeOf(key: String, value: Bitmap): Int =
            (value.byteCount / 1024).coerceAtLeast(1)
    }

    /** Items that cannot be decoded, so that scrolling does not try again. */
    private val failed = LruCache<String, Boolean>(1000)

    private val disk = ThumbDiskCache(File(appContext.cacheDir, "thumbs"), DISK_BYTES)

    /** Invoked on the main thread when thumbnails have been put into views. */
    var onPublished: (() -> Unit)? = null

    init {
        disk.trim()
        appContext.registerComponentCallbacks(object : ComponentCallbacks2 {
            override fun onTrimMemory(level: Int) {
                if (level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND) {
                    memory.evictAll()
                } else if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) {
                    memory.trimToSize(memory.maxSize() / 2)
                }
            }

            override fun onConfigurationChanged(newConfig: Configuration) = Unit

            @Deprecated("Deprecated in Java")
            override fun onLowMemory() = memory.evictAll()
        })
    }

    /** The largest thumbnail of [item] in memory, or null. */
    fun cached(item: PhotoItem): Bitmap? {
        var size = MAX_SIZE
        while (size >= STEP) {
            memory.get(keyOf(item, size))?.let { return it }
            size -= STEP
        }
        return null
    }

    /**
     * Puts the thumbnail of [item] for a square cell of [cellPx] into [target],
     * at once if it is in memory.
     */
    fun into(target: ImageView, item: PhotoItem, cellPx: Int) {
        val size = sizeFor(item, cellPx)
        val key = keyOf(item, size)
        // The default tag identifies the children of recycled cells.
        val previous = target.getTag(R.id.thumb_key) as? String
        target.setTag(R.id.thumb_key, key)
        if (previous != null && previous != key) {
            abandon(previous) { it.view?.get().let { view -> view == null || view === target } }
        }
        target.animate().cancel()
        target.alpha = 1f
        val ready = memory.get(key)
        // A smaller one is better than none until the right one is there.
        val shown = ready ?: cached(item)
        // `setImageBitmap(null)` would leave an empty drawable behind.
        if (shown != null) target.setImageBitmap(shown) else target.setImageDrawable(null)
        if (ready == null) request(key, item, size, Waiter(WeakReference(target), null, null))
    }

    /** Clears [target] and gives up what it waits for. */
    fun clear(target: ImageView) {
        val key = target.getTag(R.id.thumb_key) as? String
        target.setTag(R.id.thumb_key, null)
        target.setImageDrawable(null)
        if (key != null) abandon(key) { it.view?.get().let { view -> view == null || view === target } }
    }

    /**
     * Loads a thumbnail for something that draws it itself.  [done] is called on
     * the main thread unless [release] is called for [owner] before.
     */
    fun load(item: PhotoItem, cellPx: Int, owner: Any, done: (Bitmap) -> Unit) {
        val size = sizeFor(item, cellPx)
        request(keyOf(item, size), item, size, Waiter(null, owner, done))
    }

    /** Gives up all that [owner] waits for. */
    fun release(owner: Any) {
        synchronized(lock) {
            val iterator = requests.values.iterator()
            while (iterator.hasNext()) {
                val request = iterator.next()
                request.waiters.removeAll { it.owner === owner }
                if (request.waiters.isEmpty() && !request.started) iterator.remove()
            }
        }
    }

    private fun sizeFor(item: PhotoItem, cellPx: Int): Int {
        // Steps, so that other densities of the grid find the same ones.
        val edge = thumbnailEdge(cellPx, item.width, item.height)
        return ((edge + STEP - 1) / STEP * STEP).coerceIn(STEP, MAX_SIZE)
    }

    private fun abandon(key: String, which: (Waiter) -> Boolean) = synchronized(lock) {
        val request = requests[key] ?: return@synchronized
        request.waiters.removeAll(which)
        if (request.waiters.isEmpty() && !request.started) requests.remove(key)
    }

    private fun request(key: String, item: PhotoItem, size: Int, waiter: Waiter) {
        if (failed.get(key) != null) return
        synchronized(lock) {
            // Taken out and put back, which makes it the newest.
            val known = requests.remove(key)
            val request = known ?: Request(key, item, size)
            requests[key] = request
            if (waiter.view == null || request.waiters.none { it.view?.get() === waiter.view.get() }) {
                request.waiters.add(waiter)
            }
            if (known != null) return
        }
        executor.execute(::decodeNewest)
    }

    private fun decodeNewest() {
        val request = synchronized(lock) {
            // There can be none, when requests were given up.
            requests.values.lastOrNull { !it.started }?.also { it.started = true }
        } ?: return
        var bitmap: Bitmap? = null
        var broken = false
        try {
            bitmap = disk.get(request.key)
            if (bitmap == null) {
                bitmap = ImageDecoder.decodeThumb(
                    appContext, request.item.uri, request.item.mime, native, request.size,
                )
                disk.put(request.key, bitmap)
            }
            memory.put(request.key, bitmap)
        } catch (_: OutOfMemoryError) {
            // The next time that the item is shown tries again.
        } catch (_: Exception) {
            broken = true
        }
        if (broken) failed.put(request.key, true)
        val result = bitmap
        mainHandler.post { publish(request, result) }
    }

    private fun publish(request: Request, bitmap: Bitmap?) {
        synchronized(lock) { requests.remove(request.key) }
        if (bitmap == null) return
        var shown = false
        for (waiter in request.waiters) {
            waiter.done?.invoke(bitmap)
            val view = waiter.view?.get() ?: continue
            if (view.getTag(R.id.thumb_key) != request.key) continue
            val fade = view.drawable == null
            view.setImageBitmap(bitmap)
            shown = true
            if (fade) {
                view.alpha = 0f
                view.animate().alpha(1f).setDuration(160).setInterpolator(Ui.ease()).start()
            }
        }
        if (shown) onPublished?.invoke()
    }

    /** Date and size are part of the key, as a file can change behind its URI. */
    private fun keyOf(item: PhotoItem, size: Int): String =
        "${item.uri}#${item.dateMs}#${item.sizeBytes}#$size"

    companion object {
        private const val WORKERS = 3
        private const val CACHE_FRACTION = 4
        private const val DISK_BYTES = 96L * 1024 * 1024
        private const val STEP = 128
        private const val MAX_SIZE = 768

        @Volatile
        private var instance: ThumbLoader? = null

        fun get(context: Context): ThumbLoader = instance ?: synchronized(this) {
            instance ?: ThumbLoader(context.applicationContext).also { instance = it }
        }
    }
}

/**
 * Small LRU file cache of thumbnails under `cacheDir/thumbs`: JPEG, or PNG for
 * those with transparent parts.  Reads are synchronous on the loading worker (a
 * thumbnail has about 20 KiB); encoding, writing and trimming run on one daemon
 * thread, after the thumbnail is shown.
 */
private class ThumbDiskCache(
    private val dir: File,
    private val maxBytes: Long,
) {
    private val writer = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "thumb-disk").apply { isDaemon = true }
    }
    private var writesSinceTrim = 0

    fun get(key: String): Bitmap? {
        val file = fileFor(key)
        if (!file.isFile) return null
        runCatching { file.setLastModified(System.currentTimeMillis()) }
        if (!HeicNative.libraryLoaded) return null
        return runCatching {
            ImageNative().decodeDetailed(file.readBytes(), 0).bitmap
        }.getOrNull()
    }

    fun put(key: String, bitmap: Bitmap) {
        val file = fileFor(key)
        if (!HeicNative.libraryLoaded) return
        try {
            writer.execute {
                try {
                    if (!file.exists()) {
                        val image = ImageNative()
                        val encoded = if (bitmap.hasAlpha()) image.encodePng(bitmap)
                        else image.encodeJpeg(bitmap, JPEG_QUALITY)
                        val tmp = File(file.path + ".tmp")
                        FileOutputStream(tmp).use { it.write(encoded) }
                        tmp.renameTo(file)
                    }
                } catch (_: Exception) {
                    // Best effort: the memory cache still has the thumb.
                } catch (_: OutOfMemoryError) {
                    // The same.
                }
                if (++writesSinceTrim >= 32) {
                    writesSinceTrim = 0
                    trimNow()
                }
            }
        } catch (_: RejectedExecutionException) {
            // Loader shutting down.
        }
    }

    fun trim() {
        runCatching { writer.execute { trimNow() } }
    }

    private fun trimNow() {
        val files = dir.listFiles()?.filter { it.isFile } ?: return
        var total = files.sumOf { it.length() }
        if (total <= maxBytes) return
        val target = maxBytes * 3 / 4
        for (file in files.sortedBy { it.lastModified() }) {
            if (total <= target) break
            total -= file.length()
            file.delete()
        }
    }

    private fun fileFor(key: String): File {
        dir.mkdirs()
        return File(dir, sha1(key))
    }

    private fun sha1(text: String): String {
        val digest = MessageDigest.getInstance("SHA-1").digest(text.toByteArray())
        val hex = StringBuilder(digest.size * 2)
        for (b in digest) hex.append("%02x".format(b))
        return hex.toString()
    }

    private companion object {
        const val JPEG_QUALITY = 88
    }
}
