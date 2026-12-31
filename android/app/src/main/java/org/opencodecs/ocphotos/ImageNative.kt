package org.opencodecs.ocphotos

import android.graphics.Bitmap
import java.nio.ByteBuffer

/**
 * Bridge to `liboc_heic_jni.so`'s in-house image codecs (`oc-image`):
 * PNG / JPEG / GIF / BMP / WebP decode and PNG / baseline JPEG encode.
 * Replaces every platform still-image codec (`BitmapFactory`,
 * `Bitmap.compress`, `loadThumbnail`).
 *
 * `decode` returns a [PackedImage], as [HeicNative] does.
 */
class ImageNative {
    /** Decode any supported still image with a longest-edge cap (`0` = none). */
    external fun decode(bytes: ByteArray, maxDim: Int): ByteArray

    /** Like [decode], with the gain map of a JPEG file if there is one. */
    external fun decodeHdr(bytes: ByteArray, maxDim: Int): ByteArray

    /** Encode packed RGBA (`width * height * 4` bytes) as an RGBA PNG. */
    external fun encodePng(rgba: ByteArray, width: Int, height: Int): ByteArray

    /** Encode packed RGBA as a baseline 4:4:4 JPEG (quality 1..100). */
    external fun encodeJpeg(rgba: ByteArray, width: Int, height: Int, quality: Int): ByteArray

    external fun version(): String

    /** Decodes to a bitmap, with the gain map for an [hdr] screen. */
    fun decodeDetailed(bytes: ByteArray, maxDim: Int, hdr: Boolean = false): PackedImage {
        val packed = try {
            if (hdr) decodeHdr(bytes, maxDim) else decode(bytes, maxDim)
        } catch (e: IllegalArgumentException) {
            throw HeicDecodeException("invalid", e.message ?: "IMAGE_INVALID: decode failed")
        }
        return PackedImage.parse(packed)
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
