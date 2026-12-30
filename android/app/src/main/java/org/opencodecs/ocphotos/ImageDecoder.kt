package org.opencodecs.ocphotos

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import java.util.Locale

/** A decoded bitmap plus the metadata the info panel shows. */
data class DecodedResult(
    val bitmap: Bitmap,
    val originalWidth: Int,
    val originalHeight: Int,
    val hasAlpha: Boolean,
    val downscaled: Boolean,
    val formatLabel: String,
)

/**
 * Format dispatch for full-size and thumbnail decodes.
 *
 * Every pixel is decoded by the project's own Rust codecs: HEIC/HEIF/
 * AVIF through `oc-heif`, PNG / JPEG / GIF / BMP / WebP through
 * `oc-image`, and videos through `oc-player` ([PlaybackNative]).
 * Nothing goes through a platform codec (`BitmapFactory`,
 * `MediaMetadataRetriever`, `ContentResolver.loadThumbnail`).  EXIF
 * orientation is applied for JPEG/WebP (HEIC orientation is already
 * applied by oc-heif and is never re-applied).  All decodes are capped
 * on the longest edge by box-downscaling in Rust.
 *
 * All functions block: call them from a background executor only.
 */
object ImageDecoder {

    private val HEIC_MIMES = setOf(
        "image/heic", "image/heif", "image/heif-sequence", "image/avif",
    )
    private val HEIC_EXTS = setOf("heic", "heif", "heics", "heifs", "avif", "avifs")

    fun isHeicMime(mime: String?, name: String?): Boolean {
        if (mime != null && HEIC_MIMES.contains(mime.lowercase(Locale.US))) return true
        val ext = name?.substringAfterLast('.', "")?.lowercase(Locale.US) ?: ""
        return HEIC_EXTS.contains(ext)
    }

    fun sniffMime(name: String?): String {
        val ext = name?.substringAfterLast('.', "")?.lowercase(Locale.US) ?: ""
        return when (ext) {
            "heic", "heics" -> "image/heic"
            "heif", "heifs" -> "image/heif"
            "avif", "avifs" -> "image/avif"
            "jpg", "jpeg" -> "image/jpeg"
            "png" -> "image/png"
            "webp" -> "image/webp"
            "gif" -> "image/gif"
            "bmp" -> "image/bmp"
            "mp4", "m4v" -> "video/mp4"
            "3gp" -> "video/3gpp"
            "mkv" -> "video/x-matroska"
            "webm" -> "video/webm"
            "mov" -> "video/quicktime"
            "avi" -> "video/x-msvideo"
            else -> ""
        }
    }

    fun resolveMime(context: Context, uri: Uri, hint: String?): String {
        val reported = runCatching { context.contentResolver.getType(uri) }.getOrNull()
        if (!reported.isNullOrBlank() && !reported.equals("application/octet-stream", true)) return reported
        if (!hint.isNullOrBlank()) return hint
        return sniffMime(uri.lastPathSegment ?: "")
    }

    private fun readBytes(context: Context, uri: Uri): ByteArray =
        context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
            ?: throw HeicDecodeException("invalid", "Could not open the image Uri")

    /** Label from the leading magic bytes (falls back to the MIME hint). */
    private fun sniffFormatLabel(bytes: ByteArray, mime: String): String {
        fun startsWith(vararg prefix: Int): Boolean {
            if (bytes.size < prefix.size) return false
            for (i in prefix.indices) if ((bytes[i].toInt() and 0xFF) != prefix[i]) return false
            return true
        }
        return when {
            startsWith(0x89, 0x50, 0x4E, 0x47) -> "PNG"
            startsWith(0xFF, 0xD8, 0xFF) -> "JPEG"
            startsWith(0x47, 0x49, 0x46, 0x38) -> "GIF"
            startsWith(0x42, 0x4D) -> "BMP"
            bytes.size >= 12 && startsWith(0x52, 0x49, 0x46, 0x46) &&
                bytes[8].toInt() == 0x57 && bytes[9].toInt() == 0x45 &&
                bytes[10].toInt() == 0x42 && bytes[11].toInt() == 0x50 -> "WEBP"
            else -> formatLabelOf(mime)
        }
    }

    /**
     * Full-size decode capped so the longest edge is at most [maxDim].
     * Throws [HeicDecodeException] with a named kind, or
     * [OutOfMemoryError] (callers map it to a named error state).
     */
    fun decodeFull(
        context: Context,
        uri: Uri,
        mimeHint: String?,
        native: HeicNative,
        maxDim: Int = HeicNative.DEFAULT_MAX_DIM,
    ): DecodedResult {
        if (!HeicNative.libraryLoaded) {
            throw HeicDecodeException(
                "invalid", "The native decoder library is missing from this build (liboc_heic_jni.so)",
            )
        }
        val mime = resolveMime(context, uri, mimeHint)
        val name = uri.lastPathSegment
        val bytes = readBytes(context, uri)
        if (isHeicMime(mime, name)) {
            val photo = native.decodeDetailed(bytes, maxDim)
            return DecodedResult(
                bitmap = photo.bitmap,
                originalWidth = photo.originalWidth,
                originalHeight = photo.originalHeight,
                hasAlpha = photo.hasAlpha,
                downscaled = photo.downscaled,
                formatLabel = "HEIF",
            )
        }
        val image = ImageNative().decodeDetailed(bytes, maxDim)
        val hadAlpha = image.hasAlpha
        val rotated = applyExifOrientation(context, uri, image.bitmap)
        // A 90/270 rotation transposes the shown size vs the decoded frame.
        val transposed = rotated.width != image.bitmap.width || rotated.height != image.bitmap.height
        return DecodedResult(
            bitmap = rotated,
            originalWidth = if (transposed) image.originalHeight else image.originalWidth,
            originalHeight = if (transposed) image.originalWidth else image.originalHeight,
            hasAlpha = hadAlpha,
            downscaled = image.downscaled,
            formatLabel = sniffFormatLabel(bytes, mime),
        )
    }

    /** Thumbnail decode (~[targetPx] longest edge).  See class doc. */
    fun decodeThumb(
        context: Context,
        uri: Uri,
        mimeHint: String?,
        native: HeicNative?,
        targetPx: Int = 256,
    ): Bitmap {
        if (!HeicNative.libraryLoaded) {
            throw HeicDecodeException("invalid", "The native decoder library is missing from this build")
        }
        val mime = resolveMime(context, uri, mimeHint)
        val name = uri.lastPathSegment
        if (mime.startsWith("video/", ignoreCase = true)) {
            return videoThumb(context, uri, targetPx)
        }
        val bytes = readBytes(context, uri)
        if (isHeicMime(mime, name)) {
            val decoder = native ?: HeicNative()
            return decoder.decodeDetailed(bytes, targetPx).bitmap
        }
        val image = ImageNative().decodeDetailed(bytes, targetPx)
        return applyExifOrientation(context, uri, image.bitmap)
    }

    fun formatLabelOf(mime: String): String {
        val sub = mime.substringAfter('/', "").uppercase(Locale.US)
        return when {
            sub.startsWith("HEI") || sub.startsWith("AVIF") -> "HEIF"
            mime.startsWith("video/", ignoreCase = true) -> "Video"
            sub.isBlank() -> "Image"
            else -> sub
        }
    }

    /** Video length in ms from the container metadata via `oc-player` (0 when unknown). */
    fun videoDurationMs(context: Context, uri: Uri): Long {
        if (!PlaybackNative.libraryLoaded) return 0L
        val native = PlaybackNative()
        var handle = 0L
        return try {
            handle = native.open(readBytes(context, uri))
            if (handle == 0L) 0L else native.info(handle).let { bytes ->
                val info = PlaybackNative.parseInfo(bytes)
                info.durationNs / 1_000_000L
            }
        } catch (_: Exception) {
            0L
        } finally {
            if (handle != 0L) runCatching { native.close(handle) }
        }
    }

    /** First frame of a video, via the pure-Rust `oc-player` core. */
    private fun videoThumb(context: Context, uri: Uri, targetPx: Int): Bitmap {
        rustVideoThumb(context, uri, targetPx)?.let { return it }
        throw HeicDecodeException("invalid", "Could not decode video thumbnail")
    }

    /** First decoded frame of [uri] as a small RGBA bitmap, or null. */
    private fun rustVideoThumb(context: Context, uri: Uri, targetPx: Int): Bitmap? {
        if (!PlaybackNative.libraryLoaded) return null
        val native = PlaybackNative()
        var handle = 0L
        try {
            val bytes = readBytes(context, uri)
            handle = native.open(bytes)
            if (handle == 0L) return null
            val cap = targetPx.coerceIn(64, 512)
            val packet = native.nextVideoPacket(handle, PlaybackNative.FORMAT_RGBA, cap) ?: return null
            if (packet.format != PlaybackNative.FORMAT_RGBA ||
                packet.width <= 0 || packet.height <= 0 ||
                packet.pixels.size < packet.width * packet.height * 4
            ) return null
            val bitmap = Bitmap.createBitmap(packet.width, packet.height, Bitmap.Config.ARGB_8888)
            bitmap.copyPixelsFromBuffer(java.nio.ByteBuffer.wrap(packet.pixels))
            return bitmap
        } catch (_: Exception) {
            return null
        } catch (_: OutOfMemoryError) {
            return null
        } finally {
            if (handle != 0L) runCatching { native.close(handle) }
        }
    }

    /** Apply JPEG/WebP EXIF orientation (never correct for HEIC — not called there). */
    fun applyExifOrientation(context: Context, uri: Uri, bitmap: Bitmap): Bitmap {
        val orientation = runCatching {
            context.contentResolver.openInputStream(uri)?.use { stream ->
                ExifInterface(stream).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
            }
        }.getOrNull() ?: return bitmap
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> { matrix.postRotate(90f); matrix.postScale(-1f, 1f) }
            ExifInterface.ORIENTATION_TRANSVERSE -> { matrix.postRotate(270f); matrix.postScale(-1f, 1f) }
            else -> return bitmap
        }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) bitmap.recycle()
        return rotated
    }

    /**
     * A human-readable place for the viewer's top bar: the EXIF GPS
     * coordinates when the file carries them ("12.345, 67.890"), else
     * null.  Reverse geocoding would need a network call, so this is
     * coordinates only.
     */
    fun readLocation(context: Context, uri: Uri): String? {
        return runCatching {
            context.contentResolver.openInputStream(uri)?.use { stream ->
                val exif = ExifInterface(stream)
                val latLon = FloatArray(2)
                if (exif.getLatLong(latLon)) {
                    String.format(Locale.US, "%.4f, %.4f", latLon[0], latLon[1])
                } else {
                    null
                }
            }
        }.getOrNull()
    }

    /** EXIF basics for the info sheet; empty map when unavailable. */
    fun readExifBasics(context: Context, uri: Uri): Map<String, String> {
        val out = LinkedHashMap<String, String>()
        runCatching {
            context.contentResolver.openInputStream(uri)?.use { stream ->
                val exif = ExifInterface(stream)
                val tags = listOf(
                    ExifInterface.TAG_DATETIME_ORIGINAL to "Date",
                    ExifInterface.TAG_MAKE to "Camera make",
                    ExifInterface.TAG_MODEL to "Camera model",
                    ExifInterface.TAG_F_NUMBER to "Aperture",
                    ExifInterface.TAG_EXPOSURE_TIME to "Exposure",
                    ExifInterface.TAG_ISO_SPEED_RATINGS to "ISO",
                    ExifInterface.TAG_FOCAL_LENGTH to "Focal length",
                    ExifInterface.TAG_GPS_LATITUDE to "GPS latitude",
                    ExifInterface.TAG_GPS_LONGITUDE to "GPS longitude",
                    ExifInterface.TAG_SOFTWARE to "Software",
                    ExifInterface.TAG_IMAGE_DESCRIPTION to "Description",
                )
                for ((tag, label) in tags) {
                    exif.getAttribute(tag)?.takeIf { it.isNotBlank() }?.let { out[label] = it }
                }
                val latLon = FloatArray(2)
                if (exif.getLatLong(latLon)) {
                    out["GPS"] = "${latLon[0]}, ${latLon[1]}"
                }
            }
        }
        return out
    }
}
