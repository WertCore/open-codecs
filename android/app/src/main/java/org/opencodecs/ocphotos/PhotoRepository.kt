package org.opencodecs.ocphotos

import android.content.Context
import android.content.Intent
import android.database.Cursor
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.DocumentsContract
import android.provider.MediaStore
import android.provider.OpenableColumns
import java.io.File
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.TimeZone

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
    /** Video length in ms (0 when unknown, e.g. an unindexed file). */
    val durationMs: Long = 0,
    /** When the system removes a trashed item for good, 0 for others. */
    val expiresMs: Long = 0,
    /** The video of a Live Photo, which is a second file next to the photo. */
    val liveVideo: PhotoItem? = null,
    /** Identifies the folder, unlike its name; "" when it is not known. */
    val folderKey: String = "",
) {

    val isHeicFamily: Boolean get() = ImageDecoder.isHeicMime(mime, name)

    /** A video row (MediaStore.Video or a video file on disk). */
    val isVideo: Boolean get() = mime.startsWith("video/", ignoreCase = true)

    /** An animated GIF (treated as its own media type, like Photos does). */
    val isGif: Boolean get() = mime.equals("image/gif", ignoreCase = true) ||
        name.substringAfterLast('.', "").equals("gif", ignoreCase = true)

    val formatLabel: String
        get() = (mime.substringAfter('/', "").uppercase(Locale.US).ifBlank { "?" })
}

/**
 * Making a formatter takes much longer than using it.  They must not be shared
 * between threads, and follow the language and time zone of the device.
 */
private val dateFormats = ThreadLocal.withInitial { HashMap<String, SimpleDateFormat>() }

private fun dateFormat(pattern: String): SimpleDateFormat {
    val locale = Locale.getDefault()
    val zone = TimeZone.getDefault()
    return dateFormats.get()!!.getOrPut("$pattern|${locale.toLanguageTag()}|${zone.id}") {
        SimpleDateFormat(pattern, locale)
    }
}

fun monthLabelOf(dateMs: Long): String = dateFormat("MMMM yyyy").format(dateMs)

fun fullDateLabelOf(dateMs: Long): String = dateFormat("EEEE, MMMM d, yyyy, h:mm a").format(dateMs)

/** "0:28" / "3:05" / "1:02:33" for a media length in ms. */
fun durationLabelOf(ms: Long): String {
    if (ms <= 0) return ""
    val totalSec = ms / 1000
    val h = totalSec / 3600
    val m = (totalSec % 3600) / 60
    val s = totalSec % 60
    return if (h > 0) String.format(Locale.US, "%d:%02d:%02d", h, m, s)
    else String.format(Locale.US, "%d:%02d", m, s)
}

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

    fun addFavorites(uris: Collection<String>) {
        val set = favoriteUris() + uris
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

    /** Forgets imports that are gone. */
    private fun dropRecents(gone: Set<Uri>) {
        if (gone.isEmpty()) return
        val left = recentUris().filter { it !in gone }
        prefs.edit().putString(KEY_RECENTS, left.joinToString("\n")).apply()
        recentsCache = left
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
     * merged in (deduplicated by URI string).  On-disk images MediaStore
     * never indexed (host-share copies, sideloaded files) are merged in
     * too when the permission allows reading shared storage: a photo on
     * disk must never be invisible just because no scan ran.
     *
     * Walking the storage takes much longer than the query, so [indexed] gets
     * the items without that walk first.
     */
    fun loadItems(mediaPermissionGranted: Boolean, indexed: (List<PhotoItem>) -> Unit = {}): List<PhotoItem> {
        val byUri = LinkedHashMap<String, PhotoItem>()
        // A file can be reached both through MediaStore and as a plain
        // file; keep one entry per real file by name+size.
        val known = HashSet<String>()
        fun merge(item: PhotoItem) {
            byUri[item.uri.toString()] = item
            known.add(dedupeKey(item.name, item.sizeBytes))
        }
        if (mediaPermissionGranted) {
            queryMediaStore().forEach { merge(it) }
        }
        val gone = HashSet<Uri>()
        for (uri in recentUris()) {
            if (uri.toString() in byUri) continue
            // Without the permission, MediaStore does not say what is there.
            if (mediaPermissionGranted && isDeletedRow(uri)) {
                gone.add(uri)
                continue
            }
            resolveUri(uri)?.let { merge(it) }
        }
        dropRecents(gone)
        if (mediaPermissionGranted) {
            indexed(newestFirst(byUri.values))
            for (item in scanExternalImages()) {
                if (dedupeKey(item.name, item.sizeBytes) in known) continue
                merge(item)
            }
        }
        return newestFirst(byUri.values)
    }

    private fun newestFirst(items: Collection<PhotoItem>): List<PhotoItem> =
        withLiveVideos(items.toList()).sortedByDescending { it.dateMs }

    /** Puts the videos of Live Photos into their photos. */
    private fun withLiveVideos(items: List<PhotoItem>): List<PhotoItem> {
        val apart = prefs.getStringSet(KEY_APART, null).orEmpty()
        val pairs = livePairs(items.map { item ->
            LiveCandidate(
                if (item.uri.toString() in apart) "" else item.folderKey,
                item.name, item.durationMs,
            )
        })
        if (pairs.isEmpty()) return items
        val videos = pairs.values.toHashSet()
        return items.indices.filter { it !in videos }.map { index ->
            pairs[index]?.let { items[index].copy(liveVideo = items[it]) } ?: items[index]
        }
    }

    /** Remembers that [item] and its video only have the same name. */
    fun keepApart(item: PhotoItem) {
        val apart = prefs.getStringSet(KEY_APART, null).orEmpty() + item.uri.toString()
        prefs.edit().putStringSet(KEY_APART, apart).apply()
    }

    /**
     * What to delete or restore with the items whose URIs are [keys].  The video
     * of a Live Photo is only among it when the identifiers in both files say
     * that it belongs to the photo.  Reads these files.
     */
    fun filesOf(items: List<PhotoItem>, keys: Set<String>): FileSet {
        val chosen = items.filter { it.uri.toString() in keys }
        val known = chosen.mapTo(HashSet()) { it.uri.toString() }
        val files = chosen.flatMap { item ->
            val match = if (item.liveVideo == null) LiveMatch.UNKNOWN else MotionPhotos.match(context, item)
            if (match == LiveMatch.DIFFERENT) keepApart(item)
            filesToRemove(item.uri, item.liveVideo?.uri, match)
        } + keys.filter { it !in known }.map { Uri.parse(it) }
        return FileSet(files.distinct(), keys.size)
    }

    /** The files of a number of items. */
    class FileSet(val uris: List<Uri>, val items: Int) {
        /** Whether there are files that the user did not see as items. */
        val hasMore: Boolean get() = uris.size > items
    }

    /** What the user deleted and the system still keeps, API 30+. */
    fun loadTrashed(mediaPermissionGranted: Boolean): List<PhotoItem> {
        if (Build.VERSION.SDK_INT < 30 || !mediaPermissionGranted) return emptyList()
        val arguments = Bundle().apply {
            putInt(MediaStore.QUERY_ARG_MATCH_TRASHED, MediaStore.MATCH_ONLY)
        }
        val items = ArrayList<PhotoItem>()
        for ((collection, projection) in listOf(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI to mediaProjection(),
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI to videoProjection(),
        )) {
            runCatching {
                context.contentResolver.query(
                    collection, projection + MediaStore.MediaColumns.DATE_EXPIRES, arguments, null,
                )?.use { cursor ->
                    while (cursor.moveToNext()) rowToItem(cursor, collection)?.let { items.add(it) }
                }
            }
        }
        return newestFirst(items)
    }

    private fun dedupeKey(name: String, size: Long): String = "$name\u0000$size"

    /**
     * Walks shared storage for image files MediaStore has not indexed.
     * Files copied in through a host share or by apps that never notify
     * the media provider exist on disk but have no MediaStore row, so a
     * MediaStore-only query silently hides them.  Skips hidden dirs,
     * `Android/` (inaccessible on API 30+) and unreadable entries, and
     * is bounded so a pathological tree cannot stall a reload.
     */
    private fun scanExternalImages(): List<PhotoItem> {
        val root = Environment.getExternalStorageDirectory() ?: return emptyList()
        val out = ArrayList<PhotoItem>()
        var visited = 0
        fun walk(dir: File, depth: Int, rel: String) {
            if (depth > MAX_SCAN_DEPTH) return
            val children = runCatching { dir.listFiles() }.getOrNull() ?: return
            for (child in children) {
                if (out.size >= MAX_SCAN_IMAGES || visited >= MAX_SCAN_ENTRIES) return
                visited++
                val name = child.name
                if (name.startsWith(".")) continue
                if (child.isDirectory) {
                    if (depth == 0 && name.equals("Android", ignoreCase = true)) continue
                    walk(child, depth + 1, "$rel$name/")
                    continue
                }
                if (name.substringAfterLast('.', "").lowercase(Locale.US) !in IMAGE_EXTENSIONS) continue
                if (!child.canRead() || child.length() <= 0L) continue
                out.add(
                    PhotoItem(
                        uri = Uri.fromFile(child),
                        name = name,
                        dateMs = child.lastModified().takeIf { it > 0L } ?: System.currentTimeMillis(),
                        sizeBytes = child.length(),
                        mime = ImageDecoder.sniffMime(name),
                        width = 0,
                        height = 0,
                        bucket = child.parentFile?.name ?: "",
                        fromMediaStore = false,
                        relativePath = rel,
                        folderKey = child.parent?.let { "directory:$it" } ?: "",
                    ),
                )
            }
        }
        walk(root, 0, "")
        return out
    }

    /** Resolve an arbitrary list of content/file URIs to items (viewer queue). */
    fun resolveUris(uris: List<Uri>): List<PhotoItem> = uris.mapNotNull { resolveUri(it) }

    /** Null as well for what [MediaAccess] does not let through. */
    fun resolveUri(uri: Uri): PhotoItem? {
        if (!MediaAccess.isAllowed(context, uri)) return null
        // MediaStore rows resolve fully (date/size/dims/bucket).
        if (isMediaStoreUri(uri)) {
            queryMediaStoreItem(uri)?.let { return it }
        }
        if (uri.scheme == "file" && uri.path?.let { File(it).isFile } != true) return null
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
        return uri.scheme == "content" && uri.authority == MediaStore.AUTHORITY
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
        base.add(MediaStore.Images.Media.BUCKET_ID)
        if (Build.VERSION.SDK_INT >= 29) {
            base.add(MediaStore.Images.Media.RELATIVE_PATH)
            base.add(MediaStore.Images.Media.VOLUME_NAME)
        }
        return base.toTypedArray()
    }

    /** Same columns as [mediaProjection], against the video collection. */
    private fun videoProjection(): Array<String> {
        val base = mutableListOf(
            MediaStore.Video.Media._ID,
            MediaStore.Video.Media.DISPLAY_NAME,
            MediaStore.Video.Media.DATE_TAKEN,
            MediaStore.Video.Media.DATE_ADDED,
            MediaStore.Video.Media.SIZE,
            MediaStore.Video.Media.MIME_TYPE,
            MediaStore.Video.Media.WIDTH,
            MediaStore.Video.Media.HEIGHT,
            MediaStore.Video.Media.BUCKET_DISPLAY_NAME,
            MediaStore.Video.Media.DURATION,
        )
        base.add(MediaStore.Video.Media.BUCKET_ID)
        if (Build.VERSION.SDK_INT >= 29) {
            base.add(MediaStore.Video.Media.RELATIVE_PATH)
            base.add(MediaStore.Video.Media.VOLUME_NAME)
        }
        return base.toTypedArray()
    }

    /** Excludes pending (half-written) rows on API 29+ and trashed rows on API 30+. */
    private fun visibleSelection(): String? {
        val clauses = mutableListOf<String>()
        if (Build.VERSION.SDK_INT >= 29) clauses.add("${MediaStore.Images.Media.IS_PENDING} = 0")
        if (Build.VERSION.SDK_INT >= 30) clauses.add("${MediaStore.Images.Media.IS_TRASHED} = 0")
        return if (clauses.isEmpty()) null else clauses.joinToString(" AND ")
    }

    private fun queryMediaStore(): List<PhotoItem> {
        val items = mutableListOf<PhotoItem>()
        runCatching {
            context.contentResolver.query(
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
                mediaProjection(), visibleSelection(), null,
                "${MediaStore.Images.Media.DATE_TAKEN} DESC, ${MediaStore.Images.Media.DATE_ADDED} DESC",
            )?.use { cursor ->
                while (cursor.moveToNext()) {
                    rowToItem(cursor, MediaStore.Images.Media.EXTERNAL_CONTENT_URI)?.let { items.add(it) }
                }
            }
        }
        // Videos live in the same library (Photos shows them side by side);
        // the media-type collection splits them afterwards.
        runCatching {
            context.contentResolver.query(
                MediaStore.Video.Media.EXTERNAL_CONTENT_URI,
                videoProjection(), visibleSelection(), null,
                "${MediaStore.Video.Media.DATE_TAKEN} DESC, ${MediaStore.Video.Media.DATE_ADDED} DESC",
            )?.use { cursor ->
                while (cursor.moveToNext()) {
                    rowToItem(cursor, MediaStore.Video.Media.EXTERNAL_CONTENT_URI)?.let { items.add(it) }
                }
            }
        }
        return items
    }

    /** True only when MediaStore answered, and has no such row. */
    private fun isDeletedRow(uri: Uri): Boolean = isMediaStoreUri(uri) && runCatching {
        context.contentResolver.query(uri, arrayOf(MediaStore.MediaColumns._ID), null, null, null)
            ?.use { it.count == 0 }
    }.getOrNull() == true

    private fun queryMediaStoreItem(uri: Uri): PhotoItem? {
        var result: PhotoItem? = null
        val collection = if (isVideoUri(uri)) MediaStore.Video.Media.EXTERNAL_CONTENT_URI
        else MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        runCatching {
            context.contentResolver.query(uri, mediaProjection(), null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) result = rowToItem(cursor, collection)?.copy(uri = uri)
            }
        }
        return result
    }

    /** True when [uri] addresses the video collection (or a video file). */
    fun isVideoUri(uri: Uri): Boolean {
        if (uri.path?.contains("video", ignoreCase = true) == true) return true
        val mime = runCatching { context.contentResolver.getType(uri) }.getOrNull()
        return mime?.startsWith("video/", ignoreCase = true) == true
    }

    private fun rowToItem(cursor: Cursor, collection: Uri): PhotoItem? {
        fun idx(col: String) = cursor.getColumnIndex(col)
        fun text(col: String) = idx(col).let { if (it >= 0) cursor.getString(it) else null }
        val idIdx = idx(MediaStore.Images.Media._ID); if (idIdx < 0) return null
        val id = cursor.getLong(idIdx)
        val itemUri = android.content.ContentUris.withAppendedId(collection, id)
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
        // DURATION only exists in the video projection; images have no such column.
        val durationIdx = idx(MediaStore.Video.Media.DURATION)
        val expiresIdx = if (Build.VERSION.SDK_INT >= 30) idx(MediaStore.MediaColumns.DATE_EXPIRES) else -1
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
            durationMs = if (durationIdx >= 0 && !cursor.isNull(durationIdx)) cursor.getLong(durationIdx) else 0L,
            expiresMs = if (expiresIdx >= 0) cursor.getLong(expiresIdx) * 1000L else 0L,
            folderKey = folderKeyOf(
                Build.VERSION.SDK_INT,
                volume = text(MediaStore.MediaColumns.VOLUME_NAME),
                path = text(MediaStore.MediaColumns.RELATIVE_PATH),
                bucketId = text(MediaStore.Images.Media.BUCKET_ID),
            ),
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
        private const val KEY_APART = "not-live-photos"

        /** Extensions the filesystem fallback accepts (same set the decoders handle). */
        private val IMAGE_EXTENSIONS = setOf(
            "heic", "heif", "heics", "heifs", "avif", "avifs",
            "jpg", "jpeg", "png", "webp", "gif", "bmp",
            "mp4", "m4v", "3gp", "mkv", "webm", "mov", "avi",
        )

        /** Depth/entry/image caps keep the fallback scan bounded. */
        private const val MAX_SCAN_DEPTH = 6
        private const val MAX_SCAN_ENTRIES = 4000
        private const val MAX_SCAN_IMAGES = 2000
    }
}
