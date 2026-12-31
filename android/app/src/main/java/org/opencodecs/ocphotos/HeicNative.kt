package org.opencodecs.ocphotos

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
 * The native side returns a [PackedImage].  Orientation, mirroring and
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

    /** Like [decodeSized], never from a thumbnail, and with the gain map if there is one. */
    external fun decodeHdr(bytes: ByteArray, maxDim: Int): ByteArray

    /** Smoke test: returns e.g. `oc-heic-jni 0.1.0` (shown in the info panel). */
    external fun version(): String

    /** Decodes to a bitmap, with the gain map for an [hdr] screen. */
    fun decodeDetailed(bytes: ByteArray, maxDim: Int = DEFAULT_MAX_DIM, hdr: Boolean = false): PackedImage {
        val packed = try {
            if (hdr) decodeHdr(bytes, maxDim) else decodeSized(bytes, maxDim)
        } catch (e: IllegalArgumentException) {
            throw mapNativeError(e.message ?: "HEIC_INVALID: decode failed")
        }
        return PackedImage.parse(packed)
    }

    private fun mapNativeError(message: String): HeicDecodeException {
        val kind = Regex("""HEIC_UNSUPPORTED\[([^\]]+)\]""").find(message)?.groupValues?.get(1)
            ?: "invalid"
        return HeicDecodeException(kind, message)
    }

    companion object {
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
