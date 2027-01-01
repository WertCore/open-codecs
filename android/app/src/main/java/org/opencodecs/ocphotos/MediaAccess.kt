package org.opencodecs.ocphotos

import android.content.ContentResolver
import android.content.Context
import android.net.Uri
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.system.Os
import java.io.BufferedInputStream
import java.io.File
import java.io.IOException
import java.io.InputStream

/**
 * Which files the app opens for others.
 *
 * The viewer takes URIs from any app, and hands what is behind them on when the
 * user shares or saves it.  A URI must therefore not lead to files that only
 * this app can read, such as its settings.
 */
object MediaAccess {

    /** Whether [uri] may be opened: another provider's content or shared storage. */
    fun isAllowed(context: Context, uri: Uri): Boolean = when (uri.scheme) {
        // An authority can name a user, as in "10@com.example".
        ContentResolver.SCHEME_CONTENT ->
            uri.authority?.substringAfterLast('@').let { !it.isNullOrEmpty() && it != ShareCacheProvider.authority(context) }
        ContentResolver.SCHEME_FILE -> uri.path?.let { path ->
            @Suppress("DEPRECATION")
            val shared = listOf(Environment.getExternalStorageDirectory(), File("/storage"))
            isInside(File(path), shared, privateDirectories(context))
        } ?: false
        else -> false
    }

    private fun privateDirectories(context: Context): List<File> =
        listOf(context.dataDir) + context.getExternalFilesDirs(null).mapNotNull { it?.parentFile } +
            context.externalCacheDirs.filterNotNull()

    /**
     * Whether [file] is in one of the [allowed] directories and in none of the
     * [denied] ones, after following symbolic links and "..".
     */
    fun isInside(file: File, allowed: List<File>, denied: List<File>): Boolean = try {
        val path = file.canonicalFile
        allowed.any { path.startsWith(it.canonicalFile) } && denied.none { path.startsWith(it.canonicalFile) }
    } catch (_: IOException) {
        false
    }

    /**
     * Opens [uri] to copy it elsewhere.  Throws unless it [isAllowed] and what
     * is there starts like a picture or a video.
     */
    fun openForCopy(context: Context, uri: Uri): InputStream {
        if (!isAllowed(context, uri)) throw IOException("not a file to copy")
        val stream = context.contentResolver.openInputStream(uri) ?: throw IOException("cannot read the original")
        try {
            return requireMedia(stream)
        } catch (e: Throwable) {
            stream.close()
            throw e
        }
    }

    /**
     * Opens [uri] to read it at any place, or returns null when it is not a
     * regular file but, for example, a pipe.  Throws unless it [isAllowed], does
     * not lead to a private file of this app, and starts like a picture or video.
     */
    fun openDescriptor(context: Context, uri: Uri): ParcelFileDescriptor? {
        if (!isAllowed(context, uri)) throw IOException("not a file to open")
        val file = context.contentResolver.openFileDescriptor(uri, "r") ?: throw IOException("cannot read the original")
        try {
            if (file.statSize < 0) {
                file.close()
                return null
            }
            // What another app hands out can be a link to anywhere.
            val target = Os.readlink("/proc/self/fd/${file.fd}")
            if (leadsInto(target, privateDirectories(context))) throw IOException("not a file to open")
            val head = ByteArray(HEAD)
            val size = Os.pread(file.fileDescriptor, head, 0, HEAD, 0L)
            if (!looksLikeMedia(head.copyOf(maxOf(size, 0)))) throw IOException("neither a picture nor a video")
            return file
        } catch (e: Exception) {
            file.close()
            throw e as? IOException ?: IOException(e)
        }
    }

    /** Whether the open file [target] is in one of [directories], or cannot be told. */
    fun leadsInto(target: String, directories: List<File>): Boolean = try {
        val file = File(target.removeSuffix(" (deleted)"))
        !file.isAbsolute || directories.any { file.startsWith(it) || file.canonicalFile.startsWith(it.canonicalFile) }
    } catch (_: IOException) {
        true
    }

    /** [stream] from its start, if it starts like a picture or a video. */
    fun requireMedia(stream: InputStream): InputStream {
        val buffered = BufferedInputStream(stream, 64 * 1024)
        buffered.mark(HEAD)
        val head = ByteArray(HEAD)
        var size = 0
        while (size < HEAD) {
            val read = buffered.read(head, size, HEAD - size)
            if (read < 0) break
            size += read
        }
        buffered.reset()
        if (!looksLikeMedia(head.copyOf(size))) throw IOException("neither a picture nor a video")
        return buffered
    }

    private const val HEAD = 16
}

/** Whether a file with this start is of a kind that the app shows. */
fun looksLikeMedia(head: ByteArray): Boolean {
    fun has(at: Int, text: String) =
        head.size >= at + text.length && text.indices.all { head[at + it] == text[it].code.toByte() }
    val box = if (head.size >= 8) String(head, 4, 4, Charsets.ISO_8859_1) else ""
    return has(0, "\u0089PNG\r\n") || has(0, "\u00ff\u00d8\u00ff") || has(0, "GIF8") || has(0, "BM") ||
        (has(0, "RIFF") && (has(8, "WEBP") || has(8, "AVI "))) ||
        has(0, "\u001a\u0045\u00df\u00a3") || box in setOf("ftyp", "moov", "mdat", "wide", "free", "skip")
}
