package org.opencodecs.ocphotos

import android.content.ContentProvider
import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.MatrixCursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import java.io.File

/**
 * Serves files prepared for a share (originals or re-encoded images
 * under `cache/shared` with a .png/.jpg/.mp4/.mov/... name) as
 * `content://<applicationId>.sharecache/<name>` URIs.
 *
 * This is a deliberately minimal, framework-only equivalent of
 * AndroidX FileProvider: the provider is non-exported, URIs are only
 * readable with an explicit per-URI grant (`FLAG_GRANT_READ_URI_PERMISSION`
 * on the share intent), names are validated, and the canonical path
 * must stay inside the shared cache directory.  It exists so the app
 * needs no AndroidX dependency for sharing.
 */
class ShareCacheProvider : ContentProvider() {

    override fun onCreate(): Boolean = true

    override fun query(
        uri: Uri,
        projection: Array<out String>?,
        selection: String?,
        selectionArgs: Array<out String>?,
        sortOrder: String?,
    ): Cursor {
        val name = uri.lastPathSegment ?: ""
        val columns = projection?.toList() ?: listOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)
        val cursor = MatrixCursor(columns.toTypedArray())
        val file = context?.let { resolve(it, uri) }
        val row = columns.map { column ->
            when (column) {
                OpenableColumns.DISPLAY_NAME -> name
                OpenableColumns.SIZE -> file?.length() ?: 0L
                else -> null
            }
        }
        cursor.addRow(row)
        return cursor
    }

    override fun getType(uri: Uri): String? =
        mimeForExtension(uri.lastPathSegment?.substringAfterLast('.', "")?.lowercase() ?: "")

    override fun insert(uri: Uri, values: ContentValues?): Uri? =
        throw UnsupportedOperationException("Share cache is read-only")

    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?): Int =
        throw UnsupportedOperationException("Share cache is read-only")

    override fun update(
        uri: Uri,
        values: ContentValues?,
        selection: String?,
        selectionArgs: Array<out String>?,
    ): Int = throw UnsupportedOperationException("Share cache is read-only")

    override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor? {
        if (mode != "r") throw IllegalArgumentException("Share cache is read-only")
        val ctx = context ?: return null
        val file = resolve(ctx, uri) ?: return null
        if (!file.isFile) return null
        return ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
    }

    private fun resolve(context: Context, uri: Uri): File? {
        val name = uri.lastPathSegment ?: return null
        if (!NAME_REGEX.matches(name)) return null
        val dir = sharedDir(context)
        val file = File(dir, name)
        // Canonical containment: no "..", symlinks or encoded tricks
        // may escape cache/shared.
        val canonicalDir = dir.canonicalPath
        return if (file.canonicalPath.startsWith(canonicalDir + File.separator)) file else null
    }

    companion object {
        private val NAME_REGEX = Regex("[A-Za-z0-9._-]+")

        fun sharedDir(context: Context): File =
            File(context.cacheDir, "shared").apply { mkdirs() }

        fun authority(context: Context): String = "${context.packageName}.sharecache"

        /** MIME type for a lowercase file extension (no dot). */
        fun mimeForExtension(extension: String): String =
            when (extension.lowercase()) {
                "jpg", "jpeg" -> "image/jpeg"
                "png" -> "image/png"
                "webp" -> "image/webp"
                "gif" -> "image/gif"
                "heic" -> "image/heic"
                "heif" -> "image/heif"
                "avif" -> "image/avif"
                "mp4", "m4v" -> "video/mp4"
                "mov" -> "video/quicktime"
                "mkv" -> "video/x-matroska"
                "webm" -> "video/webm"
                "3gp" -> "video/3gpp"
                else -> "application/octet-stream"
            }

        /** Builds the shareable content URI for a file in [sharedDir]. */
        fun uriFor(context: Context, file: File): Uri =
            Uri.Builder()
                .scheme("content")
                .authority(authority(context))
                .appendPath(file.name)
                .build()
    }
}
