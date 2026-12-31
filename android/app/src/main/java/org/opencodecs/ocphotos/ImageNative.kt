package org.opencodecs.ocphotos

import android.graphics.Bitmap
import org.opencodecs.ocphotos.editor.EditLayout
import org.opencodecs.ocphotos.editor.EditState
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

    /**
     * Like [encodeJpeg], for an edited picture.  If the file [original] has a gain
     * map, the new one gets one with the same [edits]; see [PhotoEdit.pack].
     */
    external fun encodeEdited(
        original: ByteArray, edits: ByteArray, rgba: ByteArray, width: Int, height: Int, quality: Int,
    ): ByteArray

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

    fun encodeEdited(original: ByteArray, edits: ByteArray, bitmap: Bitmap, quality: Int): ByteArray =
        encodeEdited(original, edits, rgbaOf(bitmap), bitmap.width, bitmap.height, quality)

    fun encodeJpeg(bitmap: Bitmap, quality: Int): ByteArray =
        encodeJpeg(rgbaOf(bitmap), bitmap.width, bitmap.height, quality)
}

/** What an editor did to an upright picture of [width] x [height]. */
class PhotoEdit(private val state: EditState, private val width: Int, private val height: Int) {
    /**
     * For `hdr_photo::Edits::parse`: the colours as in [VideoEditConfig.encode], the
     * place as in [EditLayout.place], and the EXIF [orientation] of the pixels in the
     * file.
     */
    fun pack(orientation: Int): ByteArray {
        val look = VideoEditConfig(
            filter = state.filter,
            filterIntensity = state.filterIntensity,
            adjustments = state.adjustments,
        ).encode()
        val out = ByteBuffer.allocate(look.size + 6 * 4 + 1).put(look)
        EditLayout.of(state, width, height).place().forEach { out.putFloat(it) }
        return out.put(orientation.toByte()).array()
    }
}
