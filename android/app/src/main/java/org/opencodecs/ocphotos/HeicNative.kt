package org.opencodecs.ocphotos

import android.graphics.Bitmap
import java.nio.ByteBuffer

/**
 * Thrown when the Rust decoder rejects a file. [kind] is the stable
 * label from the native `HEIC_UNSUPPORTED[kind]: …` message (or
 * `invalid`), so the UI can show a named reason instead of a generic
 * failure: brotli, uncC-block, mini-hdr, msf1-sequence, icc,
 * unsupported-feature, invalid.
 */
class HeicDecodeException(
    val kind: String,
    message: String,
) : Exception(message)

/** Decoded bitmap plus the metadata the info panel shows. */
data class DecodedPhoto(
    val bitmap: Bitmap,
    /** Width of the fully decoded frame, before any downscale. */
    val originalWidth: Int,
    /** Height of the fully decoded frame, before any downscale. */
    val originalHeight: Int,
    /** `true` when a decoded auxiliary alpha channel was present. */
    val hasAlpha: Boolean,
    /** `true` when the Rust side box-downscaled to the cap. */
    val downscaled: Boolean,
)

/**
 * Bridge to `liboc_heic_jni.so` (Rust `oc-heif` via JNI).
 *
 * The native side returns a packed v2 buffer: 1-byte version (2),
 * 4-byte BE width, 4-byte BE height, 4-byte BE original width,
 * 4-byte BE original height, 1-byte has-alpha, 1-byte downscaled
 * flag, then row-major RGBA.  Orientation, mirroring and
 * clean-aperture are already applied by the decoder, so no EXIF
 * rotation is applied here.
 *
 * Memory (review M1): `oc-heif` decodes the full HEVC frame in Rust
 * (there is no partial decode), so the native peak is still one
 * full-size RGBA vector, but the image is box-downscaled in Rust
 * to [maxDim] on the longest edge *before* the JNI return.  With
 * the default 4096 cap the Kotlin-side copies are bounded:
 * `byte[]` <= 4096*4096*4 + 19 ~= 64 MiB and the `ARGB_8888`
 * Bitmap <= 64 MiB, instead of ~192 MiB each for a 48 MP photo.
 * Callers must still catch [OutOfMemoryError] (an `Error`, not an
 * `Exception`) and map it to a named error state.
 */
class HeicNative {
    /** Decodes HEIF/HEIC [bytes] with the default cap; see [decodeSized]. */
    external fun decode(bytes: ByteArray): ByteArray

    /**
     * Decodes with an explicit longest-edge cap in pixels
     * (`0` = no cap).  The viewer passes 4096; thumbnails pass 256.
     */
    external fun decodeSized(bytes: ByteArray, maxDim: Int): ByteArray

    /** Smoke test: returns e.g. `oc-heic-jni 0.1.0` (shown in the info panel). */
    external fun version(): String

    /** Decodes with the default [DEFAULT_MAX_DIM] cap. */
    fun decodeToBitmap(bytes: ByteArray): Bitmap =
        decodeDetailed(bytes, DEFAULT_MAX_DIM).bitmap

    /**
     * Decodes and wraps the pixels in an [Bitmap.Config.ARGB_8888]
     * bitmap, returning the original (pre-downscale) dimensions and
     * flags for the info panel.
     */
    fun decodeDetailed(bytes: ByteArray, maxDim: Int = DEFAULT_MAX_DIM): DecodedPhoto {
        val packed = try {
            if (maxDim == DEFAULT_MAX_DIM) decode(bytes) else decodeSized(bytes, maxDim)
        } catch (e: IllegalArgumentException) {
            throw mapNativeError(e.message ?: "HEIC_INVALID: decode failed")
        }
        require(packed.size >= HEADER_SIZE) { "Truncated native image buffer" }
        require((packed[0].toInt() and 0xFF) == HEADER_VERSION) {
            "Unsupported native image buffer version ${packed[0]}"
        }
        fun be32(offset: Int): Int =
            ((packed[offset].toInt() and 0xFF) shl 24) or
                ((packed[offset + 1].toInt() and 0xFF) shl 16) or
                ((packed[offset + 2].toInt() and 0xFF) shl 8) or
                (packed[offset + 3].toInt() and 0xFF)
        val width = be32(1)
        val height = be32(5)
        val originalWidth = be32(9)
        val originalHeight = be32(13)
        val hasAlpha = packed[17].toInt() != 0
        val downscaled = packed[18].toInt() != 0
        require(width > 0 && height > 0) { "Native decoder returned invalid dimensions" }
        require(originalWidth > 0 && originalHeight > 0) {
            "Native decoder returned invalid original dimensions"
        }
        val expected = HEADER_SIZE.toLong() + width.toLong() * height.toLong() * 4L
        require(packed.size.toLong() == expected) {
            "Native image buffer has ${packed.size} bytes, expected $expected"
        }
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.copyPixelsFromBuffer(ByteBuffer.wrap(packed, HEADER_SIZE, packed.size - HEADER_SIZE))
        // Opaque bitmaps are drawn without blending.
        bitmap.setHasAlpha(hasAlpha)
        return DecodedPhoto(bitmap, originalWidth, originalHeight, hasAlpha, downscaled)
    }

    private fun mapNativeError(message: String): HeicDecodeException {
        val kind = Regex("""HEIC_UNSUPPORTED\[([^\]]+)\]""").find(message)?.groupValues?.get(1)
            ?: "invalid"
        return HeicDecodeException(kind, message)
    }

    companion object {
        const val HEADER_VERSION = 2
        const val HEADER_SIZE = 19

        /** Default longest-edge cap for the full-screen viewer (review M1). */
        const val DEFAULT_MAX_DIM = 4096

        /** Longest-edge cap for thumbnails in the strip/grid picker. */
        const val THUMB_MAX_DIM = 256

        /** True when `liboc_heic_jni.so` loaded; false on emulators/builds without it staged. */
        var libraryLoaded: Boolean = false
            private set

        init {
            libraryLoaded = try {
                System.loadLibrary("oc_heic_jni")
                true
            } catch (e: UnsatisfiedLinkError) {
                false
            }
        }
    }
}
