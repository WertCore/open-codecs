package org.opencodecs.ocphotos

import android.content.Context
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
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit

/**
 * Async thumbnail loader for the grid: a small fixed worker pool
 * (HEIC thumbs via oc-heif are full HEVC decodes, so concurrency is
 * capped at 3), a two-level cache (an `LruCache` keyed by URI +
 * target size over a disk cache of PNG thumbs encoded/decoded by our
 * own `oc-image` codecs), and tag-based
 * delivery: a recycled cell whose tag no longer matches the finished
 * decode simply drops the result (the bitmap still lands in the
 * caches for a future bind).
 *
 * Every key can have several waiting views (the same photo bound into
 * a recycled cell twice, or two cells for one item); the result is
 * posted to all of them, which fixes the "second bind stays blank"
 * race of the single-target version.  The work queue is bounded: when
 * it overflows the oldest queued decode is dropped (its waiters get a
 * placeholder), and a queued task with no interested view left is
 * skipped before decoding.
 *
 * No decode ever runs on the main thread.  Call [into] on the UI
 * thread; results are posted back there.
 */
class ThumbLoader(
    private val appContext: Context,
    private val native: HeicNative?,
) {
    private val lock = Any()
    private val executor = ThreadPoolExecutor(
        WORKERS, WORKERS, 30L, TimeUnit.SECONDS,
        LinkedBlockingQueue(QUEUE_CAPACITY),
        { runnable -> Thread(runnable, "thumb-loader").apply { isDaemon = true } },
        { runnable, pool ->
            // Queue full: drop the oldest queued decode and take its slot.
            val dropped = pool.queue.poll() as? ThumbTask
            if (dropped != null) {
                synchronized(lock) { inFlight.remove(dropped.key) }
                mainHandler.post { publish(dropped.key, null) }
            }
            pool.execute(runnable)
        },
    )
    private val mainHandler = Handler(Looper.getMainLooper())

    private val memory: LruCache<String, Bitmap> = object : LruCache<String, Bitmap>(
        (Runtime.getRuntime().maxMemory() / 1024 / CACHE_FRACTION).toInt().coerceAtLeast(1024),
    ) {
        override fun sizeOf(key: String, value: Bitmap): Int =
            (value.byteCount / 1024).coerceAtLeast(1)
    }

    private val disk = ThumbDiskCache(File(appContext.cacheDir, "thumbs"), DISK_BYTES)

    /** Keys with a queued/running decode. */
    private val inFlight = HashSet<String>()

    /** Invoked on the UI thread when decoded thumbnails are attached. */
    var onPublished: (() -> Unit)? = null

    /** Views waiting for each key (weak: recycled cells may be gone). */
    private val waiters = HashMap<String, MutableSet<WeakReference<ImageView>>>()

    /** How many bound views currently want each key (for cancellation). */
    private val wanted = HashMap<String, Int>()

    init {
        disk.trim()
    }

    fun cached(item: PhotoItem, targetPx: Int = DEFAULT_PX): Bitmap? =
        memory.get(keyOf(item, targetPx))

    /** Bind [item]'s thumbnail into [target] (shown as placeholder until ready). */
    fun into(target: ImageView, item: PhotoItem, targetPx: Int = DEFAULT_PX) {
        // Quantize the target size so a pinch-density change reuses the
        // same cache entries instead of re-decoding every visible tile.
        val size = ((targetPx.coerceAtLeast(64) + 127) / 128) * 128
        val key = keyOf(item, size)
        // Store the key in a dedicated tag slot: the default tag identifies
        // recycled cell children (image/fav/check) in the gallery adapter.
        val previous = target.getTag(R.id.thumb_key) as? String
        target.setTag(R.id.thumb_key, key)
        synchronized(lock) {
            if (previous != null && previous != key) wanted[previous] = (wanted[previous] ?: 1) - 1
            wanted[key] = (wanted[key] ?: 0) + 1
            waiters.getOrPut(key) { HashSet() }.add(WeakReference(target))
        }
        memory.get(key)?.let {
            target.setImageBitmap(it)
            return
        }
        target.setImageBitmap(null)
        synchronized(lock) {
            if (!inFlight.add(key)) return
        }
        try {
            executor.execute(ThumbTask(key, item, targetPx))
        } catch (_: RejectedExecutionException) {
            synchronized(lock) { inFlight.remove(key) }
        }
    }

    private fun stillWanted(key: String): Boolean = synchronized(lock) {
        (wanted[key] ?: 0) > 0
    }

    private fun publish(key: String, bitmap: Bitmap?) {
        val targets = synchronized(lock) {
            waiters.remove(key)?.mapNotNull { it.get() } ?: emptyList()
        }
        if (bitmap == null) return
        for (view in targets) {
            if (view.getTag(R.id.thumb_key) != key) continue
            view.setImageBitmap(bitmap)
            // iOS-style soft appear instead of a hard pop-in.
            view.alpha = 0f
            view.animate().alpha(1f).setDuration(160)
                .setInterpolator(Ui.ease()).start()
        }
        if (targets.isNotEmpty()) onPublished?.invoke()
    }

    private inner class ThumbTask(
        val key: String,
        val item: PhotoItem,
        val targetPx: Int,
    ) : Runnable {
        override fun run() {
            var bitmap: Bitmap? = null
            try {
                if (!stillWanted(key)) return
                val fromDisk = disk.get(key)
                if (fromDisk != null) {
                    bitmap = fromDisk
                    memory.put(key, fromDisk)
                    return
                }
                bitmap = ImageDecoder.decodeThumb(appContext, item.uri, item.mime, native, targetPx)
                memory.put(key, bitmap)
                disk.put(key, bitmap)
            } catch (_: OutOfMemoryError) {
                // Keep the placeholder; the next bind retries.
            } catch (_: Exception) {
                // Unreadable item: leave the placeholder.
            } finally {
                synchronized(lock) { inFlight.remove(key) }
                val result = bitmap
                mainHandler.post { publish(key, result) }
            }
        }
    }

    private fun keyOf(item: PhotoItem, targetPx: Int): String = "${item.uri}#$targetPx"

    fun shutdown() {
        executor.shutdownNow()
        disk.shutdown()
    }

    companion object {
        const val DEFAULT_PX = 256
        private const val WORKERS = 3
        private const val QUEUE_CAPACITY = 48
        private const val CACHE_FRACTION = 6
        private const val DISK_BYTES = 96L * 1024 * 1024
    }
}

/**
 * Small LRU file cache of encoded thumbnails under `cacheDir/thumbs`.
 * Reads are synchronous on the loading worker (a thumb JPEG is a few
 * KiB); writes and trimming run on one daemon writer thread so the
 * decode pool is never blocked by disk I/O.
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
        val png = runCatching { ImageNative().encodePng(bitmap) }.getOrNull() ?: return
        try {
            writer.execute {
                try {
                    if (!file.exists()) {
                        val tmp = File(file.path + ".tmp")
                        FileOutputStream(tmp).use { it.write(png) }
                        tmp.renameTo(file)
                    }
                } catch (_: Exception) {
                    // Best effort: the memory cache still has the thumb.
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
        return File(dir, sha1(key) + ".png")
    }

    private fun sha1(text: String): String {
        val digest = MessageDigest.getInstance("SHA-1").digest(text.toByteArray())
        val hex = StringBuilder(digest.size * 2)
        for (b in digest) hex.append("%02x".format(b))
        return hex.toString()
    }

    fun shutdown() {
        writer.shutdownNow()
    }
}
