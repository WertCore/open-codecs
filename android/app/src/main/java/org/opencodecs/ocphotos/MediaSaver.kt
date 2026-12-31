package org.opencodecs.ocphotos

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.media.ExifInterface
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.system.ErrnoException
import android.system.OsConstants
import java.io.File
import java.io.IOException
import java.io.OutputStream

/**
 * Writes new files into the media library, under `Pictures/OpenCodecs` and
 * `Movies/OpenCodecs`.  Nothing that exists is ever overwritten.
 *
 * All functions block and are for a background thread.  Before API 29 they need
 * the permission to write to the storage.
 */
class MediaSaver(private val context: Context) {

    /** Copies the file of [item] byte by byte. */
    fun copy(item: PhotoItem, suffix: String): Uri = create(
        baseName(item) + suffix, extensionOf(item), item.mime, item,
    ) { out ->
        MediaAccess.openForCopy(context, item.uri).use { it.copyTo(out, 64 * 1024) }
    }

    /**
     * Saves an edited picture of [original]: as JPEG with the date, place and
     * camera of the original, or as PNG if parts of it are transparent.
     */
    fun savePhoto(bitmap: Bitmap, original: PhotoItem, suffix: String): Uri {
        val image = ImageNative()
        val jpeg = !bitmap.hasAlpha()
        val bytes = if (jpeg) image.encodeJpeg(bitmap, JPEG_QUALITY) else image.encodePng(bitmap)
        val (extension, mime) = if (jpeg) "jpg" to "image/jpeg" else "png" to "image/png"
        return create(baseName(original) + suffix, extension, mime, original, copyExif = jpeg) { it.write(bytes) }
    }

    /** Saves an edited video of [original], which is in [file]. */
    fun saveVideo(file: File, original: PhotoItem, suffix: String): Uri =
        create(baseName(original) + suffix, "mp4", "video/mp4", original) { out ->
            file.inputStream().use { it.copyTo(out, 256 * 1024) }
        }

    private fun create(
        base: String,
        extension: String,
        mime: String,
        original: PhotoItem,
        copyExif: Boolean = false,
        write: (OutputStream) -> Unit,
    ): Uri {
        val video = mime.startsWith("video/")
        if (Build.VERSION.SDK_INT < 29) {
            return createFile(base, extension, mime, video, original, copyExif, write)
        }
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            // The system adds a number when the name is taken.
            put(MediaStore.MediaColumns.DISPLAY_NAME, "$base.$extension")
            put(MediaStore.MediaColumns.MIME_TYPE, mime)
            put(MediaStore.MediaColumns.RELATIVE_PATH, if (video) "Movies/OpenCodecs" else "Pictures/OpenCodecs")
            if (original.dateMs > 0) put(MediaStore.MediaColumns.DATE_TAKEN, original.dateMs)
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val collection = if (video) MediaStore.Video.Media.EXTERNAL_CONTENT_URI
        else MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        val uri = resolver.insert(collection, values) ?: throw IOException("MediaStore insert failed")
        try {
            (resolver.openOutputStream(uri) ?: throw IOException("cannot write the new file")).use(write)
            if (copyExif) {
                runCatching {
                    resolver.openFileDescriptor(uri, "rw")?.use {
                        copyExif(original, ExifInterface(it.fileDescriptor))
                    }
                }
            }
            // Until here, the half-written file is hidden from other apps.
            resolver.update(uri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null)
        } catch (e: Throwable) {
            runCatching { resolver.delete(uri, null, null) }
            throw e
        }
        return uri
    }

    private fun createFile(
        base: String,
        extension: String,
        mime: String,
        video: Boolean,
        original: PhotoItem,
        copyExif: Boolean,
        write: (OutputStream) -> Unit,
    ): Uri {
        val type = if (video) Environment.DIRECTORY_MOVIES else Environment.DIRECTORY_PICTURES
        @Suppress("DEPRECATION")
        val directory = File(Environment.getExternalStoragePublicDirectory(type), "OpenCodecs").apply { mkdirs() }
        var file = File(directory, "$base.$extension")
        var number = 1
        while (!file.createNewFile()) file = File(directory, "${base}_${number++}.$extension")
        try {
            file.outputStream().use(write)
        } catch (e: Throwable) {
            file.delete()
            throw e
        }
        if (copyExif) runCatching { copyExif(original, ExifInterface(file.path)) }
        MediaScannerConnection.scanFile(context, arrayOf(file.path), arrayOf(mime), null)
        return Uri.fromFile(file)
    }

    private fun copyExif(original: PhotoItem, target: ExifInterface) {
        val source = context.contentResolver.openInputStream(original.uri)?.use { ExifInterface(it) } ?: return
        for (tag in EXIF_TAGS) source.getAttribute(tag)?.let { target.setAttribute(tag, it) }
        // The pixels are upright.
        target.setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL.toString())
        target.saveAttributes()
    }

    private fun baseName(item: PhotoItem): String =
        item.name.substringBeforeLast('.').replace(Regex("[^\\p{L}\\p{N}._ -]"), "_").ifBlank { "photo" }

    private fun extensionOf(item: PhotoItem): String =
        item.name.substringAfterLast('.', "").lowercase().takeIf { it.matches(Regex("[a-z0-9]{1,5}")) }
            ?: item.mime.substringAfter('/', "").takeIf { it.matches(Regex("[a-z0-9]{1,5}")) }
            ?: "bin"

    companion object {
        /** Whether a write failed because the storage is full. */
        fun isStorageFull(error: Throwable?): Boolean = generateSequence(error) { it.cause }.take(8).any {
            it is ErrnoException && it.errno == OsConstants.ENOSPC || it.message?.contains("ENOSPC") == true
        }

        private const val JPEG_QUALITY = 95

        private val EXIF_TAGS = arrayOf(
            ExifInterface.TAG_DATETIME, ExifInterface.TAG_DATETIME_ORIGINAL,
            ExifInterface.TAG_DATETIME_DIGITIZED, ExifInterface.TAG_SUBSEC_TIME_ORIGINAL,
            "OffsetTime", "OffsetTimeOriginal",
            ExifInterface.TAG_MAKE, ExifInterface.TAG_MODEL, "LensModel",
            ExifInterface.TAG_F_NUMBER, ExifInterface.TAG_EXPOSURE_TIME,
            ExifInterface.TAG_ISO_SPEED_RATINGS, ExifInterface.TAG_FOCAL_LENGTH,
            ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, ExifInterface.TAG_FLASH,
            ExifInterface.TAG_WHITE_BALANCE, ExifInterface.TAG_IMAGE_DESCRIPTION,
            ExifInterface.TAG_GPS_LATITUDE, ExifInterface.TAG_GPS_LATITUDE_REF,
            ExifInterface.TAG_GPS_LONGITUDE, ExifInterface.TAG_GPS_LONGITUDE_REF,
            ExifInterface.TAG_GPS_ALTITUDE, ExifInterface.TAG_GPS_ALTITUDE_REF,
        )
    }
}
