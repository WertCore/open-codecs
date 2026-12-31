package org.opencodecs.ocphotos

import android.graphics.Bitmap
import java.nio.ByteBuffer

/** Decoded still image plus the metadata the info panel shows. */
data class NativeImage(
    val bitmap: Bitmap,
    val originalWidth: Int,
    val originalHeight: Int,
    val hasAlpha: Boolean,
    val downscaled: Boolean,
)

/**
 * Bridge to `liboc_heic_jni.so`'s in-house image codecs (`oc-image`):
 * PNG / JPEG / GIF / BMP / WebP decode and PNG / baseline JPEG encode.
 * Replaces every platform still-image codec (`BitmapFactory`,
 * `Bitmap.compress`, `loadThumbnail`).
 *
 * `decode` returns the same packed v2 buffer as [HeicNative]:
 * 1-byte version (2), 4-byte BE width, 4-byte BE height, 4-byte BE
 * original width, 4-byte BE original height, 1-byte has-alpha,
 * 1-byte downscaled, then row-major RGBA.
 */
class ImageNative {
    /** Decode any supported still image with a longest-edge cap (`0` = none). */
    external fun decode(bytes: ByteArray, maxDim: Int): ByteArray

    /** Encode packed RGBA (`width * height * 4` bytes) as an RGBA PNG. */
    external fun encodePng(rgba: ByteArray, width: Int, height: Int): ByteArray

    /** Encode packed RGBA as a baseline 4:4:4 JPEG (quality 1..100). */
    external fun encodeJpeg(rgba: ByteArray, width: Int, height: Int, quality: Int): ByteArray

    external fun version(): String

    fun decodeDetailed(bytes: ByteArray, maxDim: Int): NativeImage {
        val packed = try {
            decode(bytes, maxDim)
        } catch (e: IllegalArgumentException) {
            throw HeicDecodeException("invalid", e.message ?: "IMAGE_INVALID: decode failed")
        }
        require(packed.size >= HeicNative.HEADER_SIZE) { "Truncated native image buffer" }
        require((packed[0].toInt() and 0xFF) == HeicNative.HEADER_VERSION) {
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
        val expected = HeicNative.HEADER_SIZE.toLong() + width.toLong() * height.toLong() * 4L
        require(packed.size.toLong() == expected) {
            "Native image buffer has ${packed.size} bytes, expected $expected"
        }
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.copyPixelsFromBuffer(
            ByteBuffer.wrap(packed, HeicNative.HEADER_SIZE, packed.size - HeicNative.HEADER_SIZE),
        )
        bitmap.setHasAlpha(hasAlpha)
        return NativeImage(bitmap, originalWidth, originalHeight, hasAlpha, downscaled)
    }

    /** Tightly packed RGBA bytes of [bitmap] (ARGB_8888 only; no platform codec). */
    fun rgbaOf(bitmap: Bitmap): ByteArray {
        val out = ByteArray(bitmap.width * bitmap.height * 4)
        bitmap.copyPixelsToBuffer(ByteBuffer.wrap(out))
        return out
    }

    fun encodePng(bitmap: Bitmap): ByteArray =
        encodePng(rgbaOf(bitmap), bitmap.width, bitmap.height)

    fun encodeJpeg(bitmap: Bitmap, quality: Int): ByteArray =
        encodeJpeg(rgbaOf(bitmap), bitmap.width, bitmap.height, quality)
}
