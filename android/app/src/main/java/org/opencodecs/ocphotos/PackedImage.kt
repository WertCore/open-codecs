package org.opencodecs.ocphotos

import android.annotation.TargetApi
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Gainmap
import android.hardware.display.DisplayManager
import android.os.Build
import android.view.Display
import java.nio.ByteBuffer

/**
 * An image as the native decoders return it (see `pack` in
 * `android/oc-heic-jni/src/lib.rs`): 1-byte version (2), width, height, width
 * and height before any downscale (4 bytes each, big-endian), has-alpha and
 * downscaled flags, and row-major RGBA with premultiplied alpha.  A gain map can
 * follow it.
 */
class PackedImage(
    val bitmap: Bitmap,
    val originalWidth: Int,
    val originalHeight: Int,
    val hasAlpha: Boolean,
    val downscaled: Boolean,
    val gainMap: PackedGainMap?,
) {
    companion object {
        const val VERSION = 2
        const val HEADER_SIZE = 19

        fun parse(packed: ByteArray): PackedImage {
            require(packed.size >= HEADER_SIZE) { "Truncated native image buffer" }
            require(packed[0].toInt() == VERSION) { "Unsupported native image buffer version ${packed[0]}" }
            val buffer = ByteBuffer.wrap(packed)
            val width = buffer.getInt(1)
            val height = buffer.getInt(5)
            val originalWidth = buffer.getInt(9)
            val originalHeight = buffer.getInt(13)
            require(width > 0 && height > 0 && originalWidth > 0 && originalHeight > 0) {
                "Native decoder returned invalid dimensions"
            }
            val end = HEADER_SIZE + width.toLong() * height * 4
            require(packed.size >= end) { "Native image buffer has ${packed.size} bytes, expected $end" }
            val hasAlpha = packed[17].toInt() != 0
            buffer.position(HEADER_SIZE)
            val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            bitmap.copyPixelsFromBuffer(buffer)
            // Opaque bitmaps are drawn without blending.
            bitmap.setHasAlpha(hasAlpha)
            buffer.position(end.toInt())
            val gainMap = if (buffer.hasRemaining()) PackedGainMap.parse(buffer) else null
            return PackedImage(bitmap, originalWidth, originalHeight, hasAlpha, packed[18].toInt() != 0, gainMap)
        }
    }
}

/** How much brighter the parts of a photo get on an HDR screen. */
class PackedGainMap(
    val contents: Bitmap,
    /** 17 numbers; see `pack` in `android/oc-heic-jni/src/lib.rs`. */
    private val numbers: FloatArray,
) {
    /**
     * Gives the map to [bitmap], which draws in HDR from then on where the window
     * allows it.  Both must be the same way up.
     */
    @TargetApi(34)
    fun attachTo(bitmap: Bitmap, upright: Bitmap = contents) {
        fun three(at: Int, set: (Float, Float, Float) -> Unit) = set(numbers[at], numbers[at + 1], numbers[at + 2])
        bitmap.gainmap = Gainmap(upright).apply {
            three(0, ::setRatioMin)
            three(3, ::setRatioMax)
            three(6, ::setGamma)
            three(9, ::setEpsilonSdr)
            three(12, ::setEpsilonHdr)
            minDisplayRatioForHdrTransition = numbers[15]
            displayRatioForFullHdr = numbers[16]
        }
    }

    companion object {
        private const val NUMBERS = 17

        fun parse(buffer: ByteBuffer): PackedGainMap {
            val width = buffer.getInt()
            val height = buffer.getInt()
            val numbers = FloatArray(NUMBERS) { buffer.getFloat() }
            require(width > 0 && height > 0 && buffer.remaining() >= width.toLong() * height * 4) {
                "Truncated gain map"
            }
            val contents = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            contents.copyPixelsFromBuffer(buffer)
            contents.setHasAlpha(false)
            return PackedGainMap(contents, numbers)
        }
    }
}

/**
 * The curves of HDR video that the screen shows: 1 for PQ, 2 for HLG, as
 * `grade::SCREEN_PQ` and `grade::SCREEN_HLG` in `android/oc-heic-jni`.  Windows
 * can say which curve their buffers have since Android 9.
 */
fun screenHdrTypes(context: Context): Int {
    if (Build.VERSION.SDK_INT < 28) return 0
    val display = context.getSystemService(DisplayManager::class.java)?.getDisplay(Display.DEFAULT_DISPLAY) ?: return 0
    val types = if (Build.VERSION.SDK_INT >= 34) {
        display.mode.supportedHdrTypes
    } else {
        @Suppress("DEPRECATION")
        display.hdrCapabilities?.supportedHdrTypes
    }
    return hdrTypeBits(types ?: intArrayOf())
}

/** @see screenHdrTypes */
fun hdrTypeBits(types: IntArray): Int = types.fold(0) { bits, type ->
    bits or when (type) {
        // HDR10 and HDR10+ both have the PQ curve.
        Display.HdrCapabilities.HDR_TYPE_HDR10, Display.HdrCapabilities.HDR_TYPE_HDR10_PLUS -> 1
        Display.HdrCapabilities.HDR_TYPE_HLG -> 2
        else -> 0
    }
}

/** Whether the screen can show more than SDR, and the system can use a gain map. */
fun screenShowsHdr(context: Context): Boolean {
    if (Build.VERSION.SDK_INT < 34) return false
    val display = context.getSystemService(DisplayManager::class.java)?.getDisplay(Display.DEFAULT_DISPLAY)
    return display?.isHdrSdrRatioAvailable == true
}
