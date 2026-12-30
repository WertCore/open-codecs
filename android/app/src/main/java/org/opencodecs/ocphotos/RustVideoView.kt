package org.opencodecs.ocphotos

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Handler
import android.os.Looper
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.min

/**
 * Video page driven entirely by the pure-Rust `oc-player` core via
 * [PlaybackNative]: MP4/Matroska/WebM/WAV demux and frame decode
 * happen in Rust; this view only paces frames by presentation time,
 * writes PCM16 to an [AudioTrack], and blits RGBA frames (capped at
 * [MAX_DIM] on the longest edge) letterboxed onto a [SurfaceView].
 * No platform media codecs are involved.
 *
 * A single decode thread owns the native pull loop (audio chunks are
 * pumped up to each video frame's end time; `AudioTrack` backpressure
 * plus the frame clock keep A/V roughly in sync).  The native handle
 * is serialised in Rust, so [seekTo] from the UI thread is safe while
 * decoding.  Call [release] when the page is destroyed.
 */
class RustVideoView(context: Context) : FrameLayout(context) {

    /** Single tap confirmed: the viewer toggles its chrome. */
    var onSingleTap: (() -> Unit)? = null

    /** Non-looping playback reached the end of the stream. */
    var onEnded: (() -> Unit)? = null

    /** A decode error stopped playback; [message] is the native text. */
    var onError: ((String) -> Unit)? = null

    /** Presentation time of the frame just drawn (ns), posted on the main thread. */
    var onProgress: ((Long) -> Unit)? = null

    /** Play/pause state changed (user tap, end of stream, error). */
    var onPlayStateChanged: ((Boolean) -> Unit)? = null

    @Volatile
    var isPlaying: Boolean = false
        private set

    private val surfaceView = SurfaceView(context)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val stateLock = Any()
    private val drawLock = Any()
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)

    @Volatile private var released = false
    @Volatile private var handle = 0L
    @Volatile private var generation = 0
    @Volatile private var startNs = 0L
    @Volatile private var pausedAtNs = 0L
    @Volatile private var audioPtsNs = Long.MIN_VALUE
    @Volatile private var needsFirstFrame = false

    /** Whether the player decodes on all cores, which it does once it plays. */
    @Volatile private var allThreads = false
    @Volatile private var pendingVideo: VideoPacket? = null
    @Volatile private var pendingAudio: AudioPacket? = null
    @Volatile private var pendingAudioOffset = 0
    @Volatile private var pausedBySystem = false

    private var native: PlaybackNative? = null
    private var info: PlaybackInfo? = null
    private var loopVideo = true
    private var audioTrack: AudioTrack? = null
    private var decodeThread: Thread? = null
    private var bitmap: Bitmap? = null
    @Volatile private var seeking = false

    init {
        setBackgroundColor(Color.BLACK)
        surfaceView.layoutParams = LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT,
        )
        surfaceView.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                redrawLast()
            }

            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) = Unit
            override fun surfaceDestroyed(holder: SurfaceHolder) = Unit
        })
        val gestures = GestureDetector(
            context,
            object : GestureDetector.SimpleOnGestureListener() {
                // Returning true keeps the detector receiving the rest of
                // the gesture; SimpleOnGestureListener.onDown defaults to false.
                override fun onDown(e: MotionEvent): Boolean = true

                override fun onSingleTapConfirmed(e: MotionEvent): Boolean {
                    // Tap toggles the viewer chrome (iPhone Photos); the
                    // scrubber's play/pause button controls playback.
                    onSingleTap?.invoke()
                    return true
                }
            },
        )
        // Handle taps on the container rather than the child SurfaceView:
        // the SurfaceView is purely the video output and should never be
        // able to swallow the tap that toggles the viewer chrome.
        isClickable = true
        setOnTouchListener { _, ev -> gestures.onTouchEvent(ev) }
        addView(surfaceView)

        contentDescription = context.getString(R.string.video_description)
    }

    /**
     * Takes ownership of [playerHandle] (opened via [PlaybackNative])
     * and starts the decode thread.  When [playNow] is false the
     * first frame is drawn paused (neighbour pager pages).
     */
    fun start(
        native: PlaybackNative,
        playerHandle: Long,
        mediaInfo: PlaybackInfo,
        playNow: Boolean,
        loop: Boolean = true,
    ) {
        releaseInternal(joinMs = 300)
        synchronized(stateLock) {
            released = false
            this.native = native
            handle = playerHandle
            info = mediaInfo
            loopVideo = loop
            pausedBySystem = false
            generation++
            audioPtsNs = Long.MIN_VALUE
            pendingVideo = null
            pendingAudio = null
            pendingAudioOffset = 0
            needsFirstFrame = true
            allThreads = false
            startNs = System.nanoTime()
            pausedAtNs = startNs
            isPlaying = playNow
            buildAudioTrack(mediaInfo)
            val thread = Thread({ decodeLoop() }, "oc-player-decode")
            decodeThread = thread
            thread.start()
        }
    }

    fun pause() {
        pausedBySystem = false
        synchronized(stateLock) {
            if (isPlaying) {
                isPlaying = false
                pausedAtNs = System.nanoTime()
                audioTrack?.pause()
                updatePlayGlyph()
            }
        }
    }

    /** Pauses for the activity lifecycle; [resumeFromLifecycle] undoes it. */
    fun pauseForLifecycle() {
        if (isPlaying) {
            pausedBySystem = true
            synchronized(stateLock) {
                if (isPlaying) {
                    isPlaying = false
                    pausedAtNs = System.nanoTime()
                    audioTrack?.pause()
                    updatePlayGlyph()
                }
            }
        }
    }

    fun resumeFromLifecycle() {
        if (pausedBySystem) {
            pausedBySystem = false
            resume()
        }
    }

    fun resume() {
        pausedBySystem = false
        synchronized(stateLock) {
            if (!isPlaying && handle != 0L && !released) {
                val now = System.nanoTime()
                startNs += now - pausedAtNs
                pausedAtNs = now
                isPlaying = true
                audioTrack?.play()
                updatePlayGlyph()
            }
        }
    }

    fun togglePlay() {
        if (isPlaying) pause() else resume()
    }

    /** Seeks the native player; safe to call from the UI thread. */
    fun seekTo(ptsNs: Long) {
        val target = max(0L, ptsNs)
        synchronized(stateLock) {
            val h = handle
            val n = native ?: return
            if (h == 0L || released) return
            generation++
            val ok = try {
                n.seek(h, target)
            } catch (e: Exception) {
                false
            }
            if (ok) {
                startNs = System.nanoTime() - target
                pausedAtNs = System.nanoTime()
                audioPtsNs = Long.MIN_VALUE
                pendingVideo = null
                pendingAudio = null
                pendingAudioOffset = 0
                needsFirstFrame = false
                audioTrack?.flush()
            }
        }
    }

    /** Total presentation length in nanoseconds (0 when unknown). */
    fun durationNs(): Long = info?.durationNs ?: 0L

    /** True when the media carries a video track (the scrubber needs one). */
    fun hasVideo(): Boolean = info?.hasVideo == true

    /** True while the user is dragging the seek bar; progress posts pause. */
    fun setSeeking(value: Boolean) {
        seeking = value
    }

    /** Stops the decode thread, closes the native handle, frees resources. */
    fun release() {
        releaseInternal(joinMs = 600)
    }

    override fun onDetachedFromWindow() {
        releaseInternal(joinMs = 200)
        super.onDetachedFromWindow()
    }

    private fun releaseInternal(joinMs: Long) {
        synchronized(stateLock) {
            released = true
            generation++
            isPlaying = false
            try {
                audioTrack?.pause()
            } catch (e: Exception) {
                // Track already released.
            }
        }
        val thread = decodeThread
        decodeThread = null
        if (thread != null && thread !== Thread.currentThread()) {
            try {
                thread.join(joinMs)
            } catch (e: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        synchronized(stateLock) {
            val h = handle
            handle = 0L
            if (h != 0L) {
                try {
                    native?.close(h)
                } catch (e: Exception) {
                    // Closing twice / already gone: nothing to do.
                }
            }
            native = null
            info = null
            try {
                audioTrack?.release()
            } catch (e: Exception) {
                // Already released.
            }
            audioTrack = null
            pendingVideo = null
            pendingAudio = null
            pendingAudioOffset = 0
        }
        synchronized(drawLock) {
            bitmap?.recycle()
            bitmap = null
        }
    }

    private fun buildAudioTrack(mediaInfo: PlaybackInfo) {
        audioTrack?.release()
        audioTrack = null
        if (!mediaInfo.hasAudio || mediaInfo.sampleRate <= 0) return
        val channelMask = when (mediaInfo.channels) {
            1 -> AudioFormat.CHANNEL_OUT_MONO
            2 -> AudioFormat.CHANNEL_OUT_STEREO
            6 -> AudioFormat.CHANNEL_OUT_5POINT1
            8 -> AudioFormat.CHANNEL_OUT_7POINT1
            else -> return // Unsupported layout: play silent rather than garble.
        }
        val minBuffer = AudioTrack.getMinBufferSize(
            mediaInfo.sampleRate,
            channelMask,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        if (minBuffer <= 0) return
        val track = try {
            AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_MOVIE)
                        .build(),
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setSampleRate(mediaInfo.sampleRate)
                        .setChannelMask(channelMask)
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .build(),
                )
                .setBufferSizeInBytes(minBuffer * 2)
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()
        } catch (e: Exception) {
            null
        }
        audioTrack = track
        if (isPlaying) {
            try {
                track?.play()
            } catch (e: Exception) {
                // Silent video is better than no video.
            }
        }
    }

    private fun updatePlayGlyph() {
        val playing = isPlaying
        mainHandler.post { onPlayStateChanged?.invoke(playing) }
    }

    private fun decodeLoop() {
        while (!released) {
            val h = handle
            val n = native
            if (h == 0L || n == null) {
                sleepQuietly(20)
                continue
            }
            if (!isPlaying) {
                if (needsFirstFrame) {
                    needsFirstFrame = false
                    val first = try {
                        n.nextVideoPacket(h, PlaybackNative.FORMAT_RGBA, MAX_DIM)
                    } catch (e: Exception) {
                        postError(e)
                        null
                    }
                    if (first != null) {
                        drawFrame(first)
                        postProgress(first.ptsNs)
                    }
                }
                sleepQuietly(25)
                continue
            }
            val gen = generation
            if (!allThreads) {
                allThreads = true
                try {
                    n.useAllThreads(h)
                } catch (e: Exception) {
                    postError(e)
                    pause()
                    continue
                }
            }
            // Audio-only media has no video pump driver.
            val mediaInfo = info
            if (mediaInfo != null && !mediaInfo.hasVideo) {
                val pumped = pumpAudio(h, n, Long.MAX_VALUE / 2, gen)
                if (!pumped) {
                    if (!handleEndOfStream(h, n)) break
                } else if (pendingAudio != null) {
                    // AudioTrack buffer is full: wait instead of spinning.
                    sleepQuietly(10)
                }
                continue
            }
            val packet = pendingVideo ?: try {
                n.nextVideoPacket(h, PlaybackNative.FORMAT_RGBA, MAX_DIM)
            } catch (e: Exception) {
                postError(e)
                pause()
                null
            }
            pendingVideo = null
            if (packet == null) {
                if (!handleEndOfStream(h, n)) break
                continue
            }
            pumpAudio(h, n, packet.ptsNs + max(packet.durationNs, 0L), gen)
            if (released || gen != generation) continue
            if (!isPlaying) {
                pendingVideo = packet
                continue
            }
            val waitNs = startNs + packet.ptsNs - System.nanoTime()
            if (waitNs > 0) {
                sleepQuietly(waitNs / 1_000_000L)
            } else if (waitNs < -LATE_DROP_NS) {
                // Too far behind (a slow software decode on this device):
                // re-sync the clock to this frame and draw it.  Dropping
                // without re-syncing leaves every later frame late too, so
                // nothing would ever be drawn again.
                startNs = System.nanoTime() - packet.ptsNs
            }
            if (released || gen != generation) continue
            if (!isPlaying) {
                pendingVideo = packet
                continue
            }
            drawFrame(packet)
            postProgress(packet.ptsNs)
        }
    }

    /** Returns true when looping restarted the stream. */
    private fun handleEndOfStream(h: Long, n: PlaybackNative): Boolean {
        if (released) return false
        if (loopVideo) {
            val ok = try {
                n.seek(h, 0L)
            } catch (e: Exception) {
                false
            }
            if (ok) {
                synchronized(stateLock) {
                    if (!released) {
                        generation++
                        startNs = System.nanoTime()
                        pausedAtNs = startNs
                        audioPtsNs = Long.MIN_VALUE
                        pendingVideo = null
                        pendingAudio = null
                        pendingAudioOffset = 0
                        audioTrack?.flush()
                    }
                }
                return true
            }
        }
        pause()
        mainHandler.post { onEnded?.invoke() }
        sleepQuietly(50)
        return true
    }

    /**
     * Writes audio chunks covering presentation time up to [untilPtsNs]
     * (or until the track buffer fills when the stream has no video).
     * Uses non-blocking writes so a full AudioTrack buffer never stalls
     * the video decode/pacing thread; a partial chunk is remembered in
     * [pendingAudio]/[pendingAudioOffset] and resumed on the next pump.
     * Returns false when the audio stream ended or failed.
     */
    private fun pumpAudio(h: Long, n: PlaybackNative, untilPtsNs: Long, gen: Int): Boolean {
        val track = audioTrack ?: return true
        val mediaInfo = info ?: return true
        if (!mediaInfo.hasAudio) return true
        var sawAny = false
        while (!released && gen == generation) {
            var chunk = pendingAudio
            if (chunk == null) {
                if (audioPtsNs != Long.MIN_VALUE && audioPtsNs >= untilPtsNs) break
                chunk = try {
                    n.nextAudioPacket(h, AUDIO_CHUNK_FRAMES)
                } catch (e: Exception) {
                    postError(e)
                    pause()
                    return false
                } ?: return sawAny
                sawAny = true
                if (audioPtsNs == Long.MIN_VALUE) {
                    audioPtsNs = chunk.ptsNs
                }
                pendingAudio = chunk
                pendingAudioOffset = 0
            }
            val total = chunk.pcm16.size
            var offset = pendingAudioOffset
            var full = false
            while (offset < total && !released && gen == generation) {
                val written = try {
                    track.write(chunk.pcm16, offset, total - offset, AudioTrack.WRITE_NON_BLOCKING)
                } catch (e: Exception) {
                    -1
                }
                if (written < 0) {
                    // AudioTrack write failed: drop audio, keep video going.
                    pendingAudio = null
                    pendingAudioOffset = 0
                    return true
                }
                if (written == 0) {
                    full = true
                    break
                }
                offset += written
            }
            pendingAudioOffset = offset
            if (released || gen != generation) return true
            if (offset < total) {
                // Buffer full mid-chunk; resume from this offset next pump.
                if (full) break
                break
            }
            pendingAudio = null
            pendingAudioOffset = 0
            val rate = chunk.sampleRate.takeIf { it > 0 } ?: mediaInfo.sampleRate
            if (rate > 0) {
                audioPtsNs = chunk.ptsNs + chunk.frames * 1_000_000_000L / rate
            }
            if (untilPtsNs == Long.MAX_VALUE / 2) break // Audio-only: one chunk per pump.
        }
        return true
    }

    private fun drawFrame(packet: VideoPacket) {
        if (packet.format != PlaybackNative.FORMAT_RGBA || packet.width <= 0 || packet.height <= 0) return
        val holder = surfaceView.holder
        if (!holder.surface.isValid) return
        synchronized(drawLock) {
            val bmp = obtainBitmap(packet.width, packet.height) ?: return
            try {
                bmp.copyPixelsFromBuffer(ByteBuffer.wrap(packet.pixels))
            } catch (e: Exception) {
                return
            }
            var canvas: Canvas? = null
            try {
                canvas = holder.lockCanvas() ?: return
                paintFrame(canvas, bmp)
            } catch (e: Exception) {
                // Surface went away mid-draw; the next frame retries.
            } finally {
                if (canvas != null) {
                    try {
                        holder.unlockCanvasAndPost(canvas)
                    } catch (e: Exception) {
                        // Surface destroyed while posting.
                    }
                }
            }
        }
    }

    private fun obtainBitmap(width: Int, height: Int): Bitmap? {
        val current = bitmap
        if (current != null && current.width == width && current.height == height && !current.isRecycled) {
            return current
        }
        current?.recycle()
        val created = try {
            Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        } catch (e: OutOfMemoryError) {
            null
        }
        bitmap = created
        return created
    }

    private fun paintFrame(canvas: Canvas, bmp: Bitmap) {
        canvas.drawColor(Color.BLACK)
        val cw = canvas.width.toFloat()
        val ch = canvas.height.toFloat()
        if (cw <= 0f || ch <= 0f) return
        val scale = min(cw / bmp.width, ch / bmp.height)
        val dw = bmp.width * scale
        val dh = bmp.height * scale
        val left = (cw - dw) / 2f
        val top = (ch - dh) / 2f
        canvas.drawBitmap(bmp, null, RectF(left, top, left + dw, top + dh), paint)
    }

    private fun redrawLast() {
        val holder = surfaceView.holder
        if (!holder.surface.isValid) return
        synchronized(drawLock) {
            val bmp = bitmap?.takeIf { !it.isRecycled } ?: return
            var canvas: Canvas? = null
            try {
                canvas = holder.lockCanvas() ?: return
                paintFrame(canvas, bmp)
            } catch (e: Exception) {
                // Surface not ready yet.
            } finally {
                if (canvas != null) {
                    try {
                        holder.unlockCanvasAndPost(canvas)
                    } catch (e: Exception) {
                        // Surface destroyed while posting.
                    }
                }
            }
        }
    }

    private fun postProgress(ptsNs: Long) {
        if (seeking) return
        mainHandler.post {
            if (released || seeking) return@post
            onProgress?.invoke(ptsNs)
        }
    }

    private fun postError(e: Exception) {
        val message = e.message ?: e.javaClass.simpleName
        mainHandler.post { onError?.invoke(message) }
    }

    private fun dp(value: Int): Int = Ui.dp(context, value)

    private fun sleepQuietly(ms: Long) {
        if (ms <= 0) return
        try {
            Thread.sleep(ms)
        } catch (e: InterruptedException) {
            Thread.currentThread().interrupt()
        }
    }

    companion object {
        /** Longest RGBA edge handed to the seed surfaces (phone-sized). */
        const val MAX_DIM = 1920

        private const val AUDIO_CHUNK_FRAMES = 2048
        private const val LATE_DROP_NS = 300_000_000L
    }
}
