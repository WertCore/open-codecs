package org.opencodecs.ocphotos

import android.content.Context
import android.content.Intent
import android.database.Cursor
import android.net.Uri
import android.os.Build
import android.provider.DocumentsContract
import android.provider.MediaStore
import android.provider.OpenableColumns
import java.io.File
import java.text.SimpleDateFormat
import java.util.Locale

/** One photo in the library, from MediaStore or from an SAF/import URI. */
data class PhotoItem(
    val uri: Uri,
    val name: String,
    val dateMs: Long,
    val sizeBytes: Long,
    val mime: String,
    val width: Int,
    val height: Int,
    /** MediaStore bucket (folder) name, "" for imports. */
    val bucket: String,
    val fromMediaStore: Boolean,
) {
    val isHeicFamily: Boolean get() = ImageDecoder.isHeicMime(mime, name)
    val formatLabel: String
        get() = (mime.substringAfter('/', "").uppercase(Locale.US).ifBlank { "?" })
    val isFavorite: Boolean get() = false // resolved via PhotoRepository at bind time
}

/** Broad format category used by the smart albums. */
enum class PhotoKind { HEIC, JPEG, PNG, OTHER }

fun PhotoItem.kind(): PhotoKind {
    val m = mime.lowercase(Locale.US)
    return when {
        isHeicFamily -> PhotoKind.HEIC
        m.contains("jpeg") || m.contains("jpg") -> PhotoKind.JPEG
        m.contains("png") -> PhotoKind.PNG
        else -> PhotoKind.OTHER
    }
}

fun monthKeyOf(dateMs: Long): String {
    val fmt = SimpleDateFormat("yyyy-MM", Locale.US)
    return fmt.format(dateMs)
}

fun monthLabelOf(dateMs: Long): String =
    SimpleDateFormat("MMMM yyyy", Locale.US).format(dateMs)

fun yearLabelOf(dateMs: Long): String =
    SimpleDateFormat("yyyy", Locale.US).format(dateMs)

fun fullDateLabelOf(dateMs: Long): String =
    SimpleDateFormat("EEEE, MMMM d, yyyy · h:mm a", Locale.getDefault()).format(dateMs)

/**
 * Library data source: MediaStore (`MediaStore.Images`) merged with
 * app imports (SAF picker + VIEW/SEND intents, remembered as
 * recents with best-effort persistable grants).  Favorites are a
 * persisted set of URI strings.
 *
 * Recents deliberately reuse the pre-gallery viewer's SharedPreferences
 * file/keys (`oc-heic-viewer` / `recents`) so existing imports carry over.
 */
class PhotoRepository(private val context: Context) {

    private val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    // ---------------- Favorites ----------------

    fun favoriteUris(): Set<String> {
        val stored = prefs.getString(KEY_FAVORITES, null)
        return if (stored.isNullOrEmpty()) emptySet() else stored.split("\n").filter { it.isNotBlank() }.toSet()
    }

    fun isFavorite(uri: Uri): Boolean = uri.toString() in favoriteUris()

    fun setFavorite(uri: Uri, favorite: Boolean) {
        val set = favoriteUris().toMutableSet()
        if (favorite) set.add(uri.toString()) else set.remove(uri.toString())
        prefs.edit().putString(KEY_FAVORITES, set.joinToString("\n")).apply()
    }

    // ---------------- Recents / imports ----------------

    fun recentUris(): List<Uri> {
        val stored = prefs.getString(KEY_RECENTS, null)
        if (stored.isNullOrEmpty()) return emptyList()
        return stored.split("\n").filter { it.isNotBlank() }.mapNotNull { runCatching { Uri.parse(it) }.getOrNull() }
    }

    fun addRecent(uri: Uri) {
        val list = recentUris().map { it.toString() }.toMutableList()
        val value = uri.toString()
        list.remove(value)
        list.add(0, value)
        prefs.edit().putString(KEY_RECENTS, list.take(24).joinToString("\n")).apply()
    }

    fun takePersistable(uri: Uri) {
        try {
            context.contentResolver.takePersistableUriPermission(
                uri, Intent.FLAG_GRANT_READ_URI_PERMISSION,
            )
        } catch (_: SecurityException) {
            // Sender did not offer a persistable grant; the photo still
            // displays for this session and is kept as a (best-effort) recent.
        }
    }

    // ---------------- Loading ----------------

    /**
     * All library items, newest first.  MediaStore rows are included
     * only when [mediaPermissionGranted]; imports (recents) are always
     * merged in (deduplicated by URI string).
     */
    fun loadItems(mediaPermissionGranted: Boolean): List<PhotoItem> {
        val byUri = LinkedHashMap<String, PhotoItem>()
        if (mediaPermissionGranted) {
            queryMediaStore()?.forEach { byUri[it.uri.toString()] = it }
        }
        for (uri in recentUris()) {
            if (uri.toString() !in byUri) {
                resolveUri(uri)?.let { byUri[it.uri.toString()] = it }
            }
        }
        return byUri.values.sortedByDescending { it.dateMs }
    }

    /** Resolve an arbitrary list of content/file URIs to items (viewer queue). */
    fun resolveUris(uris: List<Uri>): List<PhotoItem> =
        uris.mapNotNull { resolveUri(it) }

    fun resolveUri(uri: Uri): PhotoItem? {
        // MediaStore rows resolve fully (date/size/dims/bucket).
        if (isMediaStoreUri(uri)) {
            queryMediaStoreItem(uri)?.let { return it }
        }
        val name = queryOpenable(uri, OpenableColumns.DISPLAY_NAME)
            ?: uri.lastPathSegment ?: uri.toString()
        val size = queryOpenableLong(uri, OpenableColumns.SIZE)
            ?: uri.path?.let { runCatching { File(it).length() }.getOrNull() }
            ?: 0L
        val mime = runCatching { context.contentResolver.getType(uri) }.getOrNull()
            ?: ImageDecoder.sniffMime(name)
        val date = queryDateAdded(uri) ?: System.currentTimeMillis()
        return PhotoItem(
            uri = uri, name = name, dateMs = date, sizeBytes = size,
            mime = mime, width = 0, height = 0, bucket = "", fromMediaStore = false,
        )
    }

    fun isMediaStoreUri(uri: Uri): Boolean {
        val auth = uri.authority ?: return false
        return auth.contains("media", ignoreCase = true) || uri.path?.contains("/media/") == true
    }

    private fun mediaProjection(): Array<String> {
        val base = mutableListOf(
            MediaStore.Images.Media._ID,
            MediaStore.Images.Media.DISPLAY_NAME,
            MediaStore.Images.Media.DATE_TAKEN,
            MediaStore.Images.Media.DATE_ADDED,
            MediaStore.Images.Media.SIZE,
            MediaStore.Images.Media.MIME_TYPE,
            MediaStore.Images.Media.WIDTH,
            MediaStore.Images.Media.HEIGHT,
            MediaStore.Images.Media.BUCKET_DISPLAY_NAME,
        )
        if (Build.VERSION.SDK_INT >= 29) base.add(MediaStore.Images.Media.RELATIVE_PATH)
        return base.toTypedArray()
    }

    private fun queryMediaStore(): List<PhotoItem>? {
        val items = mutableListOf<PhotoItem>()
        runCatching {
            context.contentResolver.query(
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
                mediaProjection(), null, null,
                "${MediaStore.Images.Media.DATE_TAKEN} DESC, ${MediaStore.Images.Media.DATE_ADDED} DESC",
            )?.use { cursor ->
                while (cursor.moveToNext()) {
                    rowToItem(cursor)?.let { items.add(it) }
                }
            }
        }
        return items
    }

    private fun queryMediaStoreItem(uri: Uri): PhotoItem? {
        var result: PhotoItem? = null
        runCatching {
            context.contentResolver.query(uri, mediaProjection(), null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) result = rowToItem(cursor)
            }
        }
        return result
    }

    private fun rowToItem(cursor: Cursor): PhotoItem? {
        fun idx(col: String) = cursor.getColumnIndex(col)
        val idIdx = idx(MediaStore.Images.Media._ID); if (idIdx < 0) return null
        val id = cursor.getLong(idIdx)
        val itemUri = android.content.ContentUris.withAppendedId(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id,
        )
        val takenIdx = idx(MediaStore.Images.Media.DATE_TAKEN)
        val addedIdx = idx(MediaStore.Images.Media.DATE_ADDED)
        val taken = if (takenIdx >= 0) cursor.getLong(takenIdx) else 0L
        val added = if (addedIdx >= 0) cursor.getLong(addedIdx) * 1000L else 0L
        val nameIdx = idx(MediaStore.Images.Media.DISPLAY_NAME)
        val sizeIdx = idx(MediaStore.Images.Media.SIZE)
        val mimeIdx = idx(MediaStore.Images.Media.MIME_TYPE)
        val wIdx = idx(MediaStore.Images.Media.WIDTH)
        val hIdx = idx(MediaStore.Images.Media.HEIGHT)
        val bucketIdx = idx(MediaStore.Images.Media.BUCKET_DISPLAY_NAME)
        val mime = if (mimeIdx >= 0) cursor.getString(mimeIdx) ?: "" else ""
        val name = if (nameIdx >= 0) cursor.getString(nameIdx) ?: itemUri.lastPathSegment ?: "" else ""
        return PhotoItem(
            uri = itemUri,
            name = if (name.isBlank()) mime.ifBlank { "photo" } else name,
            dateMs = if (taken > 0) taken else added,
            sizeBytes = if (sizeIdx >= 0 && !cursor.isNull(sizeIdx)) cursor.getLong(sizeIdx) else 0L,
            mime = mime.ifBlank { ImageDecoder.sniffMime(name) },
            width = if (wIdx >= 0) cursor.getInt(wIdx) else 0,
            height = if (hIdx >= 0) cursor.getInt(hIdx) else 0,
            bucket = if (bucketIdx >= 0) cursor.getString(bucketIdx) ?: "" else "",
            fromMediaStore = true,
        )
    }

    private fun queryOpenable(uri: Uri, column: String): String? {
        if (uri.scheme != "content") return null
        return runCatching {
            context.contentResolver.query(uri, arrayOf(column), null, null, null)?.use { c ->
                if (c.moveToFirst() && !c.isNull(0)) c.getString(0) else null
            }
        }.getOrNull()
    }

    private fun queryOpenableLong(uri: Uri, column: String): Long? {
        if (uri.scheme != "content") return null
        return runCatching {
            context.contentResolver.query(uri, arrayOf(column), null, null, null)?.use { c ->
                if (c.moveToFirst() && !c.isNull(0)) c.getLong(0) else null
            }
        }.getOrNull()
    }

    private fun queryDateAdded(uri: Uri): Long? {
        if (uri.scheme != "content") return null
        return runCatching {
            context.contentResolver.query(
                uri, arrayOf(MediaStore.Images.Media.DATE_ADDED), null, null, null,
            )?.use { c ->
                if (c.moveToFirst() && !c.isNull(0) && c.getLong(0) > 0) c.getLong(0) * 1000L else null
            }
        }.getOrNull()
    }

    // ---------------- Delete ----------------

    /**
     * Direct delete for file/SAF URIs and pre-API-30 MediaStore rows.
     * API 30+ MediaStore deletes should go through
     * `MediaStore.createDeleteRequest` from an Activity (system
     * confirmation); see the callers.
     */
    fun deleteDirect(uri: Uri): Boolean {
        return try {
            when {
                uri.scheme == "file" -> uri.path?.let { File(it).delete() } ?: false
                DocumentsContract.isDocumentUri(context, uri) ->
                    runCatching { DocumentsContract.deleteDocument(context.contentResolver, uri) }.getOrDefault(false)
                isMediaStoreUri(uri) -> context.contentResolver.delete(uri, null, null) > 0
                else -> runCatching { context.contentResolver.delete(uri, null, null) > 0 }.getOrDefault(false)
            }
        } catch (_: Exception) {
            false
        }
    }

    companion object {
        const val PREFS = "oc-heic-viewer"
        const val KEY_RECENTS = "recents"
        const val KEY_FAVORITES = "favorites"
    }
}
