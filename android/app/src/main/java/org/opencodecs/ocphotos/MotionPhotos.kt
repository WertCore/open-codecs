package org.opencodecs.ocphotos

import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.util.LruCache
import java.nio.ByteBuffer
import java.util.concurrent.Executors

/** Bridge to `android/oc-heic-jni/src/motion.rs`.  The descriptors stay open. */
class MotionNative {
    /** Offset, length and time of the photo in the video (µs or -1), 8 bytes each, or null. */
    external fun find(fd: Int): ByteArray?

    /** The identifier that a Live Photo and its video share, if [fd] has one. */
    external fun livePhotoId(fd: Int): String?
}

/** The video of a motion photo: a part of the photo's file, or a file of its own. */
data class MotionClip(
    val uri: Uri,
    val offset: Long,
    /** 0 for a whole file. */
    val length: Long,
    /** Time of the photo in the video, or -1 when it is not known. */
    val stillUs: Long,
)

/**
 * Finds the videos of motion photos.  A photo whose video is in a second file
 * already comes with it ([PhotoItem.liveVideo]); for others, looking takes a few
 * small reads of the file, so what is known is kept.
 */
object MotionPhotos {

    private class Answer(val clip: MotionClip?)

    private val known = LruCache<String, Answer>(4000)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val executor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "motion-photos").apply {
            isDaemon = true
            priority = Thread.MIN_PRIORITY
        }
    }

    private fun keyOf(item: PhotoItem) = "${item.uri}#${item.dateMs}#${item.sizeBytes}"

    /** JPEG and the HEIF family are the formats with motion photos. */
    private fun canHave(item: PhotoItem): Boolean =
        !item.isVideo && (item.isHeicFamily || item.mime.equals("image/jpeg", ignoreCase = true))

    /** Whether [item] is a motion photo, or null when nobody has looked yet. */
    fun isKnown(item: PhotoItem): Boolean? = when {
        item.liveVideo != null -> true
        !canHave(item) -> false
        else -> known.get(keyOf(item))?.let { it.clip != null }
    }

    /** The video of [item], or null.  Reads the file; not for the main thread. */
    fun find(context: Context, item: PhotoItem): MotionClip? {
        item.liveVideo?.let { return MotionClip(it.uri, 0, 0, -1) }
        if (!canHave(item) || !HeicNative.libraryLoaded) return null
        val key = keyOf(item)
        known.get(key)?.let { return it.clip }
        val clip = try {
            descriptor(context, item.uri)?.use { file ->
                MotionNative().find(file.fd)?.let { bytes ->
                    val fields = ByteBuffer.wrap(bytes)
                    MotionClip(item.uri, fields.long, fields.long, fields.long)
                }
            }
        } catch (_: Exception) {
            // Perhaps it can be read later.
            return null
        }
        known.put(key, Answer(clip))
        return clip
    }

    /**
     * Calls [done] on the main thread if [item] is a motion photo.  [wanted] is
     * asked before the file is read, for cells that show something else by then.
     */
    fun look(context: Context, item: PhotoItem, wanted: () -> Boolean, done: () -> Unit) {
        val app = context.applicationContext
        executor.execute {
            if (wanted() && find(app, item) != null) mainHandler.post(done)
        }
    }

    /**
     * Whether the two files of [item] belong together: they do unless both have
     * an identifier and these differ.  Not for the main thread.
     */
    fun belongTogether(context: Context, item: PhotoItem): Boolean {
        val video = item.liveVideo ?: return true
        if (!HeicNative.libraryLoaded) return true
        fun id(uri: Uri) = runCatching {
            descriptor(context, uri)?.use { MotionNative().livePhotoId(it.fd) }
        }.getOrNull()
        val photoId = id(item.uri) ?: return true
        return photoId == (id(video.uri) ?: return true)
    }

    /** A descriptor that can be read at any place, which a pipe cannot. */
    private fun descriptor(context: Context, uri: Uri): ParcelFileDescriptor? {
        val file = context.contentResolver.openFileDescriptor(uri, "r") ?: return null
        if (file.statSize >= 0) return file
        file.close()
        return null
    }
}
