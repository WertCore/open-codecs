package org.opencodecs.ocphotos

import android.content.Context
import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import android.util.LruCache
import android.widget.ImageView
import java.util.concurrent.Executors

/**
 * Async thumbnail loader for the grid: a small fixed worker pool
 * (HEIC thumbs via oc-heif are full HEVC decodes, so concurrency is
 * capped at 3), an `LruCache` keyed by URI + target size, and
 * tag-based cancellation — a recycled cell whose tag no longer
 * matches the finished decode simply drops the result (the bitmap
 * still lands in the cache for a future bind).
 *
 * No decode ever runs on the main thread.  Call [into] on the UI
 * thread; results are posted back there.
 */
class ThumbLoader(
    private val appContext: Context,
    private val native: HeicNative?,
) {
    private val executor = Executors.newFixedThreadPool(WORKERS)
    private val mainHandler = Handler(Looper.getMainLooper())

    private val cache: LruCache<String, Bitmap> = object : LruCache<String, Bitmap>(
        (Runtime.getRuntime().maxMemory() / 1024 / CACHE_FRACTION).toInt().coerceAtLeast(1024),
    ) {
        override fun sizeOf(key: String, value: Bitmap): Int =
            (value.byteCount / 1024).coerceAtLeast(1)
    }

    private val inFlight = mutableSetOf<String>()

    fun cached(item: PhotoItem, targetPx: Int = DEFAULT_PX): Bitmap? =
        cache.get(keyOf(item, targetPx))

    /** Bind [item]'s thumbnail into [target] (shown as placeholder until ready). */
    fun into(target: ImageView, item: PhotoItem, targetPx: Int = DEFAULT_PX) {
        val key = keyOf(item, targetPx)
        target.tag = key
        cache.get(key)?.let {
            target.setImageBitmap(it)
            return
        }
        target.setImageBitmap(null)
        synchronized(inFlight) {
            if (!inFlight.add(key)) return
        }
        executor.execute {
            val bmp: Bitmap? = try {
                ImageDecoder.decodeThumb(appContext, item.uri, item.mime, native, targetPx)
            } catch (_: Exception) {
                null
            } catch (_: OutOfMemoryError) {
                null
            }
            if (bmp != null) cache.put(key, bmp)
            synchronized(inFlight) { inFlight.remove(key) }
            if (bmp != null) {
                mainHandler.post {
                    if (target.tag == key) target.setImageBitmap(bmp)
                }
            }
        }
    }

    private fun keyOf(item: PhotoItem, targetPx: Int): String = "${item.uri}#$targetPx"

    fun shutdown() {
        executor.shutdownNow()
    }

    companion object {
        const val DEFAULT_PX = 256
        private const val WORKERS = 3
        private const val CACHE_FRACTION = 6
    }
}
