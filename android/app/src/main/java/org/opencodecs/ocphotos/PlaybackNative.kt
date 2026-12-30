package org.opencodecs.ocphotos

/**
 * Media metadata returned by [PlaybackNative.info] (77-byte v1 buffer,
 * big-endian; see the Rust `playback` module in `android/oc-heic-jni`).
 */
data class PlaybackInfo(
    val durationNs: Long,
    val hasVideo: Boolean,
    val videoWidth: Int,
    val videoHeight: Int,
    val fpsMilli: Int,
    val hasAudio: Boolean,
    val sampleRate: Int,
    val channels: Int,
    val videoCodec: String,
    val audioCodec: String,
    val container: String,
)

/**
 * One decoded video frame from [PlaybackNative.nextVideo].
 * [pixels] is packed RGBA8 (format 0), NV12 (1) or P010 (2);
 * [width]/[height] are the payload dimensions (RGBA is rotated upright
 * per the container's display matrix and may be downscaled from
 * [originalWidth]/[originalHeight]; NV12/P010 stay in coded orientation).
 */
class VideoPacket(
    val ptsNs: Long,
    val durationNs: Long,
    val width: Int,
    val height: Int,
    val originalWidth: Int,
    val originalHeight: Int,
    val bitDepth: Int,
    val chromaIdc: Int,
    val format: Int,
    val pixels: ByteArray,
)

/** One decoded audio chunk: interleaved little-endian PCM16. */
class AudioPacket(
    val ptsNs: Long,
    val frames: Int,
    val sampleRate: Int,
    val channels: Int,
    val pcm16: ByteArray,
)

/**
 * Bridge to the `oc-player` playback core inside `liboc_heic_jni.so`
 * (pure-Rust MP4/Matroska/WebM/WAV demux plus AVC/HEVC/AV1/VP8/VP9/VVC
 * video and AAC/MP3 audio decode; no platform codecs are used).
 *
 * [open] returns an opaque handle (0 on failure, after throwing
 * `IllegalArgumentException` with a `PLAYBACK_INVALID: ...` message);
 * every other call takes that handle, and [close] releases it.
 * [nextVideo] and [nextAudio] return `null` at end of stream.
 * Calls are thread-safe: the native side serialises access to the
 * player, so seeking from the UI thread while a decode thread is
 * pulling frames is safe (it simply waits for the current call).
 */
class PlaybackNative {
    /** Opens media already in memory; returns the player handle. */
    external fun open(bytes: ByteArray): Long

    /** Opens media from a filesystem path; returns the player handle. */
    external fun openPath(path: String): Long

    /** Packed media info for [handle]; see [PlaybackInfo]. */
    external fun info(handle: Long): ByteArray

    /**
     * Next video frame. [format]: 0 = RGBA (box-downscaled to
     * [maxDim] on the longest edge, 0 = no cap), 1 = NV12, 2 = P010.
     * Returns `null` at end of stream.
     */
    external fun nextVideo(handle: Long, format: Int, maxDim: Int): ByteArray?

    /**
     * Next audio chunk of at most [maxFrames] frames per channel.
     * Returns `null` at end of stream.
     */
    external fun nextAudio(handle: Long, maxFrames: Int): ByteArray?

    /** Seeks to [ptsNs] (presentation time, nanoseconds). */
    external fun seek(handle: Long, ptsNs: Long): Boolean

    /**
     * Decodes video on all cores from now on.  Files open with one
     * thread, which is best for a thumbnail or a single frame: each
     * further thread takes the memory of a picture.  Playback goes on
     * at the next frame.
     */
    external fun useAllThreads(handle: Long): Boolean

    /** Releases the player behind [handle]; 0 is a no-op. */
    external fun close(handle: Long)

    /** Smoke test: returns e.g. `oc-player-jni 0.1.0`. */
    external fun version(): String

    /** Opens [bytes] and parses its info in one call. */
    fun openWithInfo(bytes: ByteArray): Pair<Long, PlaybackInfo> {
        val handle = open(bytes)
        require(handle != 0L) { "PLAYBACK_INVALID: open returned no handle" }
        return handle to parseInfo(info(handle))
    }

    /** Fetches and parses the next video packet, or null at EOS. */
    fun nextVideoPacket(handle: Long, format: Int = FORMAT_RGBA, maxDim: Int = 0): VideoPacket? {
        val packed = nextVideo(handle, format, maxDim) ?: return null
        return parseVideo(packed)
    }

    /** Fetches and parses the next audio packet, or null at EOS. */
    fun nextAudioPacket(handle: Long, maxFrames: Int = 4096): AudioPacket? {
        val packed = nextAudio(handle, maxFrames) ?: return null
        return parseAudio(packed)
    }

    companion object {
        const val FORMAT_RGBA = 0
        const val FORMAT_NV12 = 1
        const val FORMAT_P010 = 2

        const val INFO_VERSION = 1
        const val INFO_SIZE = 77
        const val VIDEO_VERSION = 1
        const val VIDEO_HEADER_SIZE = 36
        const val AUDIO_VERSION = 1
        const val AUDIO_HEADER_SIZE = 19

        /** True when `liboc_heic_jni.so` loaded (shared with [HeicNative]). */
        val libraryLoaded: Boolean get() = HeicNative.libraryLoaded

        private fun be32(bytes: ByteArray, offset: Int): Int =
            ((bytes[offset].toInt() and 0xFF) shl 24) or
                ((bytes[offset + 1].toInt() and 0xFF) shl 16) or
                ((bytes[offset + 2].toInt() and 0xFF) shl 8) or
                (bytes[offset + 3].toInt() and 0xFF)

        private fun be64(bytes: ByteArray, offset: Int): Long =
            (be32(bytes, offset).toLong() shl 32) or
                (be32(bytes, offset + 4).toLong() and 0xFFFF_FFFFL)

        private fun be16(bytes: ByteArray, offset: Int): Int =
            ((bytes[offset].toInt() and 0xFF) shl 8) or
                (bytes[offset + 1].toInt() and 0xFF)

        private fun fixedName(bytes: ByteArray, offset: Int): String {
            var end = offset
            val limit = minOf(offset + 16, bytes.size)
            while (end < limit && bytes[end] != 0.toByte()) end++
            return String(bytes, offset, end - offset, Charsets.US_ASCII)
        }

        fun parseInfo(packed: ByteArray): PlaybackInfo {
            require(packed.size >= INFO_SIZE) { "Truncated playback info buffer" }
            require((packed[0].toInt() and 0xFF) == INFO_VERSION) {
                "Unsupported playback info version ${packed[0]}"
            }
            return PlaybackInfo(
                durationNs = be64(packed, 1),
                hasVideo = packed[9].toInt() != 0,
                videoWidth = be32(packed, 10),
                videoHeight = be32(packed, 14),
                fpsMilli = be32(packed, 18),
                hasAudio = packed[22].toInt() != 0,
                sampleRate = be32(packed, 23),
                channels = be16(packed, 27),
                videoCodec = fixedName(packed, 29),
                audioCodec = fixedName(packed, 45),
                container = fixedName(packed, 61),
            )
        }

        fun parseVideo(packed: ByteArray): VideoPacket {
            require(packed.size >= VIDEO_HEADER_SIZE) { "Truncated video packet" }
            require((packed[0].toInt() and 0xFF) == VIDEO_VERSION) {
                "Unsupported video packet version ${packed[0]}"
            }
            return VideoPacket(
                ptsNs = be64(packed, 1),
                durationNs = be64(packed, 9),
                width = be32(packed, 17),
                height = be32(packed, 21),
                originalWidth = be32(packed, 25),
                originalHeight = be32(packed, 29),
                bitDepth = packed[33].toInt() and 0xFF,
                chromaIdc = packed[34].toInt() and 0xFF,
                format = packed[35].toInt() and 0xFF,
                pixels = packed.copyOfRange(VIDEO_HEADER_SIZE, packed.size),
            )
        }

        fun parseAudio(packed: ByteArray): AudioPacket {
            require(packed.size >= AUDIO_HEADER_SIZE) { "Truncated audio packet" }
            require((packed[0].toInt() and 0xFF) == AUDIO_VERSION) {
                "Unsupported audio packet version ${packed[0]}"
            }
            val channels = be16(packed, 17)
            val frames = be32(packed, 9)
            val expected = AUDIO_HEADER_SIZE.toLong() + frames.toLong() * channels.toLong() * 2L
            require(packed.size.toLong() == expected) {
                "Audio packet has ${packed.size} bytes, expected $expected"
            }
            return AudioPacket(
                ptsNs = be64(packed, 1),
                frames = frames,
                sampleRate = be32(packed, 13),
                channels = channels,
                pcm16 = packed.copyOfRange(AUDIO_HEADER_SIZE, packed.size),
            )
        }
    }
}
