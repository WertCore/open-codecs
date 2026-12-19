package org.opencodecs.ocphotos

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import android.os.Build
import android.util.Size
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
 * HEIC/HEIF/AVIF go through the Rust `oc-heif` JNI decoder (the
 * project's own engine, with the 4096 px box-downscale cap).  JPEG /
 * PNG / WebP / GIF go through the framework `BitmapFactory` with
 * `inSampleSize` computed from a bounds pass, plus EXIF orientation
 * where present (HEIC orientation is already applied by oc-heif and
 * is never re-applied).  Thumbnails for HEIC first try the platform
 * thumbnail cache (`ContentResolver.loadThumbnail`, API 29+) and
 * fall back to our decoder at a small cap — the full HEVC decode per
 * HEIC thumbnail is the expensive path, bounded by the thumb
 * loader's worker pool and LRU cache.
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
        val mime = resolveMime(context, uri, mimeHint)
        val name = uri.lastPathSegment
        return if (isHeicMime(mime, name)) {
            if (!HeicNative.libraryLoaded) {
                throw HeicDecodeException(
                    "invalid", "The native HEIC decoder library is missing from this build (liboc_heic_jni.so)",
                )
            }
            val photo = native.decodeDetailed(readBytes(context, uri), maxDim)
            DecodedResult(
                bitmap = photo.bitmap,
                originalWidth = photo.originalWidth,
                originalHeight = photo.originalHeight,
                hasAlpha = photo.hasAlpha,
                downscaled = photo.downscaled,
                formatLabel = "HEIF",
            )
        } else {
            val bounds = decodeBounds(context, uri)
                ?: throw HeicDecodeException("invalid", "Unsupported image format")
            val sample = computeSampleSize(bounds.first, bounds.second, maxDim)
            val options = BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val bitmap = context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, options)
            } ?: throw HeicDecodeException("invalid", "Could not decode this image")
            // Capture alpha before rotation may recycle the source (review L14).
            val hadAlpha = bitmap.hasAlpha()
            val rotated = applyExifOrientation(context, uri, bitmap)
            // A 90/270 rotation transposes the shown size vs the bounds.
            val transposed = rotated.width != bounds.first && rotated.width == bounds.second
            DecodedResult(
                bitmap = rotated,
                originalWidth = if (transposed) bounds.second else bounds.first,
                originalHeight = if (transposed) bounds.first else bounds.second,
                hasAlpha = hadAlpha,
                downscaled = sample > 1,
                formatLabel = formatLabelOf(mime),
            )
        }
    }

    /** Thumbnail decode (~[targetPx] longest edge).  See class doc. */
    fun decodeThumb(
        context: Context,
        uri: Uri,
        mimeHint: String?,
        native: HeicNative?,
        targetPx: Int = 256,
    ): Bitmap {
        val mime = resolveMime(context, uri, mimeHint)
        val name = uri.lastPathSegment
        if (mime.startsWith("video/", ignoreCase = true)) {
            // Videos thumb by a one-frame extract, not a bitmap decode.
            return videoThumb(context, uri, targetPx)
        }
        if (isHeicMime(mime, name)) {
            // Prefer the platform thumbnail cache when available
            // (often a device HEIF decode, much cheaper than ours).
            if (Build.VERSION.SDK_INT >= 29) {
                runCatching {
                    context.contentResolver.loadThumbnail(uri, Size(targetPx, targetPx), null)
                }.getOrNull()?.let { return it }
            }
            if (native != null && HeicNative.libraryLoaded) {
                return native.decodeDetailed(readBytes(context, uri), targetPx).bitmap
            }
            throw HeicDecodeException("invalid", "Native HEIC decoder unavailable")
        }
        val bounds = decodeBounds(context, uri)
            ?: throw HeicDecodeException("invalid", "Unsupported image format")
        val sample = computeSampleSize(bounds.first, bounds.second, targetPx)
        val options = BitmapFactory.Options().apply { inSampleSize = sample }
        val bitmap = context.contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, options)
        } ?: throw HeicDecodeException("invalid", "Could not decode thumbnail")
        return applyExifOrientation(context, uri, bitmap)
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

    /** Video length in ms from the container metadata (0 when unknown). */
    fun videoDurationMs(context: Context, uri: Uri): Long {
        val retriever = android.media.MediaMetadataRetriever()
        return try {
            retriever.setDataSource(context, uri)
            retriever.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 0L
        } catch (_: Exception) {
            0L
        } finally {
            runCatching { retriever.release() }
        }
    }

    /** First frame of a video, via the framework thumbnail extractor. */
    private fun videoThumb(context: Context, uri: Uri, targetPx: Int): Bitmap {
        val retriever = android.media.MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            val frame = retriever.getFrameAtTime(0L)
            if (frame != null) {
                val longest = maxOf(frame.width, frame.height)
                if (longest <= targetPx) return frame
                val scale = targetPx.toFloat() / longest
                val scaled = Bitmap.createScaledBitmap(
                    frame,
                    (frame.width * scale).toInt().coerceAtLeast(1),
                    (frame.height * scale).toInt().coerceAtLeast(1),
                    true,
                )
                if (scaled !== frame) frame.recycle()
                return scaled
            }
        } catch (_: Exception) {
            // Unreadable video: fall through to the named error.
        } finally {
            runCatching { retriever.release() }
        }
        throw HeicDecodeException("invalid", "Could not decode video thumbnail")
    }

    private fun decodeBounds(context: Context, uri: Uri): Pair<Int, Int>? {
        return runCatching {
            context.contentResolver.openInputStream(uri)?.use { stream ->
                val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                BitmapFactory.decodeStream(stream, null, opts)
                if (opts.outWidth > 0 && opts.outHeight > 0) Pair(opts.outWidth, opts.outHeight) else null
            }
        }.getOrNull()
    }

    /** Largest power of two such that both sides stay >= the cap when
     *  halving once more would drop the longest edge below [maxDim]. */
    fun computeSampleSize(width: Int, height: Int, maxDim: Int): Int {
        if (width <= 0 || height <= 0 || maxDim <= 0) return 1
        var sample = 1
        var w = width
        var h = height
        while (maxOf(w, h) > maxDim) {
            val nw = w / 2
            val nh = h / 2
            if (nw < 1 || nh < 1) break
            // Halve only while the result still covers the cap-ish
            // target with headroom; standard power-of-two sampling.
            if (maxOf(nw, nh) < maxDim / 2 && sample > 1) break
            w = nw; h = nh; sample *= 2
            if (maxOf(w, h) <= maxDim) break
        }
        return sample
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
