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
    /** MediaStore RELATIVE_PATH (API 29+), "" otherwise. */
    val relativePath: String = "",
) {
    val isHeicFamily: Boolean get() = ImageDecoder.isHeicMime(mime, name)
    val formatLabel: String
        get() = (mime.substringAfter('/', "").uppercase(Locale.US).ifBlank { "?" })
}

private fun dateFormat(pattern: String): SimpleDateFormat =
    SimpleDateFormat(pattern, Locale.getDefault())

fun monthKeyOf(dateMs: Long): String = dateFormat("yyyy-MM").format(dateMs)

fun monthLabelOf(dateMs: Long): String = dateFormat("MMMM yyyy").format(dateMs)

fun yearLabelOf(dateMs: Long): String = dateFormat("yyyy").format(dateMs)

fun dayLabelOf(dateMs: Long): String = dateFormat("EEEE, MMMM d").format(dateMs)

fun fullDateLabelOf(dateMs: Long): String = dateFormat("EEEE, MMMM d, yyyy · h:mm a").format(dateMs)

/**
 * Library data source: MediaStore (`MediaStore.Images`) merged with
 * app imports (SAF picker + VIEW/SEND intents, remembered as
 * recents with best-effort persistable grants).  Favorites are a
 * persisted set of URI strings.
 *
 * Rows still pending (an in-flight save, or an orphan from a failed
 * one) and trashed rows are excluded from the query so the library
 * never shows half-written files.  Recents are cached in memory: the
 * album filter used to parse SharedPreferences once per item.
 *
 * Recents deliberately reuse the pre-gallery viewer's SharedPreferences
 * file/keys (`oc-heic-viewer` / `recents`) so existing imports carry over.
 */
class PhotoRepository(private val context: Context) {

    private val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    @Volatile
    private var recentsCache: List<Uri>? = null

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
        recentsCache?.let { return it }
        val stored = prefs.getString(KEY_RECENTS, null)
        val list = if (stored.isNullOrEmpty()) {
            emptyList()
        } else {
            stored.split("\n").filter { it.isNotBlank() }
                .mapNotNull { runCatching { Uri.parse(it) }.getOrNull() }
        }
        recentsCache = list
        return list
    }

    fun addRecent(uri: Uri) {
        val list = recentUris().map { it.toString() }.toMutableList()
        val value = uri.toString()
        list.remove(value)
        list.add(0, value)
        val trimmed = list.take(24)
        prefs.edit().putString(KEY_RECENTS, trimmed.joinToString("\n")).apply()
        recentsCache = trimmed.mapNotNull { runCatching { Uri.parse(it) }.getOrNull() }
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
    fun resolveUris(uris: List<Uri>): List<PhotoItem> = uris.mapNotNull { resolveUri(it) }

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

    /** Excludes pending (half-written) rows on API 29+ and trashed rows on API 30+. */
    private fun visibleSelection(): String? {
        val clauses = mutableListOf<String>()
        if (Build.VERSION.SDK_INT >= 29) clauses.add("${MediaStore.Images.Media.IS_PENDING} = 0")
        if (Build.VERSION.SDK_INT >= 30) clauses.add("${MediaStore.Images.Media.IS_TRASHED} = 0")
        return if (clauses.isEmpty()) null else clauses.joinToString(" AND ")
    }

    private fun queryMediaStore(): List<PhotoItem>? {
        val items = mutableListOf<PhotoItem>()
        runCatching {
            context.contentResolver.query(
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
                mediaProjection(), visibleSelection(), null,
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
        val pathIdx = idx(MediaStore.Images.Media.RELATIVE_PATH)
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
            relativePath = if (pathIdx >= 0) cursor.getString(pathIdx) ?: "" else "",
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
