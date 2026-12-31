package org.opencodecs.ocphotos

import org.opencodecs.ocphotos.editor.Adjustment
import org.opencodecs.ocphotos.editor.CropAspect
import org.opencodecs.ocphotos.editor.PhotoFilter
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * State the video editor hands to the native preview/export pipeline.
 * Everything that changes the pixels, the timeline or the audio output lives
 * here; [encode] turns it into the shared 100-byte big-endian config consumed
 * by the Rust `video_edit::RenderConfig::parse` (both `PlaybackNative.nativeSetRender`
 * and `VideoExportNative.start` read the same layout).
 */
data class VideoEditConfig(
    val mute: Boolean = false,
    val quarterTurns: Int = 0,
    val flipHorizontal: Boolean = false,
    val aspect: CropAspect = CropAspect.ORIGINAL,
    val filter: PhotoFilter = PhotoFilter.ORIGINAL,
    val filterIntensity: Float = 1f,
    val adjustments: Map<Adjustment, Float> = emptyMap(),
    val trimStartNs: Long = 0L,
    val trimEndNs: Long = 0L,
    /** Of the saved sound, from 0 to 1. */
    val volume: Float = 1f,
) {
    /** True when colour or geometry work needs a full re-encode on export. */
    val hasLook: Boolean
        get() = (filter != PhotoFilter.ORIGINAL && filterIntensity > 0f) ||
            adjustments.values.any { kotlin.math.abs(it) >= Adjustment.NEUTRAL_EPSILON }

    val hasGeometry: Boolean
        get() = ((quarterTurns % 4) + 4) % 4 != 0 || flipHorizontal || aspect != CropAspect.ORIGINAL

    /** True when a saved video has another volume, or no sound. */
    val hasVolume: Boolean
        get() = mute || volume < 0.995f

    /** True when an export has to code the pictures again. */
    val codesAgain: Boolean
        get() = hasLook || flipHorizontal || aspect != CropAspect.ORIGINAL

    /**
     * Builds the shared 100-byte big-endian render/export config.  [maxDim]
     * limits the preview, [exportEdge] the short side of an export that codes
     * the pictures again; 0 keeps the size.
     */
    fun encode(maxDim: Int = 0, exportEdge: Int = 0): ByteArray {
        val bytes = ByteArray(CONFIG_LEN)
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN)
        buffer.put(0, 1) // version
        buffer.put(1, if (mute) 1 else 0)
        buffer.put(2, (((quarterTurns % 4) + 4) % 4).toByte())
        buffer.put(3, if (flipHorizontal) 1 else 0)
        val ratio = aspect.ratio
        if (ratio == null) {
            buffer.putInt(4, 0)
            buffer.putInt(8, 0)
        } else if (aspect == CropAspect.SQUARE) {
            buffer.putInt(4, 1)
            buffer.putInt(8, 1)
        } else {
            // Ratios are small exact fractions (16:9, 4:3, 3:2); store them as
            // integer numerator/denominator so the native crop math is exact.
            val (num, den) = when (aspect) {
                CropAspect.RATIO_16_9 -> 16 to 9
                CropAspect.RATIO_4_3 -> 4 to 3
                CropAspect.RATIO_3_2 -> 3 to 2
                else -> 1 to 1
            }
            buffer.putInt(4, num)
            buffer.putInt(8, den)
        }
        buffer.putInt(12, filter.ordinal)
        buffer.putFloat(16, filterIntensity.coerceIn(0f, 1f))
        for (adj in Adjustment.values()) {
            buffer.putFloat(20 + adj.ordinal * 4, adjustments[adj] ?: 0f)
        }
        buffer.putInt(72, maxDim.coerceAtLeast(0))
        buffer.putInt(76, exportEdge.coerceAtLeast(0))
        buffer.putLong(80, trimStartNs.coerceAtLeast(0L))
        buffer.putLong(88, trimEndNs.coerceAtLeast(0L))
        buffer.putFloat(96, volume.coerceIn(0f, 1f))
        return bytes
    }

    companion object {
        /** Matches `video_edit::CONFIG_LEN` on the Rust side. */
        const val CONFIG_LEN = 100
    }
}

/**
 * Bridge to the pure-Rust video export (`android/oc-heic-jni/src/export.rs`),
 * which runs on its own thread.  A video that is only trimmed, turned or muted
 * keeps its coded samples; others are coded again as HEVC in the size of the
 * source.  Sound is copied in both cases, unless its volume changes.
 */
class VideoExportNative {

    /** Starts an export; returns an opaque job handle or 0 on invalid args. */
    external fun start(src: String, out: String, config: ByteArray): Long

    /** Whether a video made from [src] has its sound (false if there is none). */
    external fun keepsSound(src: String): Boolean

    /** 0..999 while running, 1000 done, -1 failed/cancelled. */
    external fun progress(handle: Long): Int

    /** Failure text once [progress] reports -1, else null. */
    external fun error(handle: Long): String?

    /** Requests cancellation (the worker stops at the next frame boundary). */
    external fun cancel(handle: Long)

    /** Joins the worker and frees the job; safe after cancel. */
    external fun release(handle: Long)

    companion object {
        /** How [error] starts when the storage is full (`export::NO_SPACE`). */
        const val NO_SPACE = "EXPORT_NO_SPACE"

        /** And when the sound is in too many parts (`export::SOUND_PARTS`). */
        const val SOUND_PARTS = "EXPORT_SOUND_PARTS"

        /** And when the volume of its sound cannot change (`sound::SOUND_VOLUME`). */
        const val SOUND_VOLUME = "EXPORT_SOUND_VOLUME"

        /** And when its sound cannot be cut without a rest (`export::SOUND_CUT`). */
        const val SOUND_CUT = "EXPORT_SOUND_CUT"

        val libraryLoaded: Boolean get() = HeicNative.libraryLoaded
    }
}
