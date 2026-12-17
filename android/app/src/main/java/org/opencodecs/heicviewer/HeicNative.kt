package org.opencodecs.heicviewer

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

/**
 * Bridge to `liboc_heic_jni.so` (Rust `oc-heif` via JNI).
 *
 * The native side returns a packed buffer: 4-byte big-endian width,
 * 4-byte big-endian height, 1-byte has-alpha flag, then row-major RGBA.
 * Orientation, mirroring and clean-aperture are already applied by the
 * decoder, so no EXIF rotation is applied here.
 */
class HeicNative {
    /** Decodes HEIF/HEIC [bytes] to a packed RGBA buffer (see class doc). */
    external fun decode(bytes: ByteArray): ByteArray

    /** Smoke test: returns e.g. `oc-heic-jni 0.1.0`. */
    external fun version(): String

    /** Decodes and wraps the pixels in an [Bitmap.Config.ARGB_8888] bitmap. */
    fun decodeToBitmap(bytes: ByteArray): Bitmap {
        val packed = try {
            decode(bytes)
        } catch (e: IllegalArgumentException) {
            throw mapNativeError(e.message ?: "HEIC_INVALID: decode failed")
        }
        require(packed.size >= 9) { "Truncated native image buffer" }
        fun be32(offset: Int): Int =
            ((packed[offset].toInt() and 0xFF) shl 24) or
                ((packed[offset + 1].toInt() and 0xFF) shl 16) or
                ((packed[offset + 2].toInt() and 0xFF) shl 8) or
                (packed[offset + 3].toInt() and 0xFF)
        val width = be32(0)
        val height = be32(4)
        require(width > 0 && height > 0) { "Native decoder returned invalid dimensions" }
        val expected = 9L + width.toLong() * height.toLong() * 4L
        require(packed.size.toLong() == expected) {
            "Native image buffer has ${packed.size} bytes, expected $expected"
        }
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.copyPixelsFromBuffer(ByteBuffer.wrap(packed, 9, packed.size - 9))
        return bitmap
    }

    private fun mapNativeError(message: String): HeicDecodeException {
        val kind = Regex("""HEIC_UNSUPPORTED\[([^\]]+)\]""").find(message)?.groupValues?.get(1)
            ?: if (message.startsWith("HEIC_INVALID")) "invalid" else "invalid"
        return HeicDecodeException(kind, message)
    }

    companion object {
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
