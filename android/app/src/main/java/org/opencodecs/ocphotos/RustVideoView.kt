package org.opencodecs.ocphotos

import android.content.Context
import android.graphics.Color
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Handler
import android.os.Looper
import android.view.GestureDetector
import android.view.Gravity
import android.view.MotionEvent
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Video page backed by the pure-Rust `oc-player` core through
 * [PlaybackNative].  [start] hands the opened player to a native Rust
 * playback session: that thread decodes and paces frames, writes RGBA
 * straight into the SurfaceView's `ANativeWindow` (SurfaceFlinger
 * scales/rotates the buffer) and pumps PCM16 into AAudio.  There are no
 * per-frame JNI calls, byte arrays, Bitmaps or Canvases.
 *
 * This view sizes the SurfaceView to the presentation aspect ratio,
 * forwards input/lifecycle controls and polls progress/play-state/end/
 * error events on the main thread.  Call [release] when the page is
 * destroyed.
 */
class RustVideoView(context: Context) : FrameLayout(context) {

    /** Single tap confirmed: the viewer toggles its chrome. */
    var onSingleTap: (() -> Unit)? = null

    /** Non-looping playback reached the end of the stream. */
    var onEnded: (() -> Unit)? = null

    /** A decode error stopped playback; [message] is the native text. */
    var onError: ((String) -> Unit)? = null

    /** Presentation time of the frame just drawn (ns), on the main thread. */
    var onProgress: ((Long) -> Unit)? = null

    /** Play/pause state changed (user tap, end of stream, error). */
    var onPlayStateChanged: ((Boolean) -> Unit)? = null

    /** The screen stays on while a video plays. */
    @Volatile
    var isPlaying: Boolean = false
        private set(value) {
            field = value
            keepScreenOn = value
            updateAudioFocus()
        }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val audioManager = context.getSystemService(AudioManager::class.java)
    private var hasFocus = false
    private var muted = false

    /** Music of another app pauses for a video with sound, and goes on after it. */
    private val focusRequest by lazy {
        AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
            .setAudioAttributes(
                AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_MOVIE).build(),
            )
            .setOnAudioFocusChangeListener({ change ->
                if (change == AudioManager.AUDIOFOCUS_LOSS || change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) {
                    hasFocus = false
                    pause()
                }
            }, mainHandler)
            .build()
    }

    private fun updateAudioFocus() {
        val wanted = isPlaying && !muted && info?.hasAudio == true
        if (wanted == hasFocus || audioManager == null) return
        hasFocus = wanted
        // Without it, the video plays all the same.
        if (wanted) audioManager.requestAudioFocus(focusRequest) else audioManager.abandonAudioFocusRequest(focusRequest)
    }

    private val surfaceView = AspectSurfaceView(context)
    private val stateLock = Any()

    @Volatile private var released = false
    @Volatile private var session = 0L
    @Volatile private var seeking = false
    @Volatile private var pausedBySystem = false

    private var native: PlaybackNative? = null
    private var info: PlaybackInfo? = null
    private var loopVideo = true

    private val pollRunnable = object : Runnable {
        override fun run() {
            val h: Long
            val n: PlaybackNative?
            synchronized(stateLock) {
                if (released || session == 0L) return
                h = session
                n = native
            }
            if (n == null) return
            try {
                // The editor can change geometry (rotate, flip, crop), which
                // changes the presentation dimensions; keep the SurfaceView
                // aspect in sync while the session is alive.
                val packed = n.nativeDisplaySize(h)
                val displayWidth = (packed ushr 32).toInt()
                val displayHeight = (packed and 0xFFFF_FFFFL).toInt()
                if (displayWidth > 0 && displayHeight > 0) {
                    surfaceView.setAspect(displayWidth.toFloat() / displayHeight.toFloat())
                }
                val progress = n.nativeTakeProgress(h)
                if (progress != Long.MIN_VALUE && !seeking) {
                    onProgress?.invoke(progress)
                }
                val events = n.nativeTakeEvents(h)
                if ((events and PlaybackNative.EVENT_STATE_CHANGED) != 0) {
                    val playing = (events and PlaybackNative.EVENT_PLAYING) != 0
                    if (isPlaying != playing) {
                        isPlaying = playing
                        onPlayStateChanged?.invoke(playing)
                    }
                }
                if ((events and PlaybackNative.EVENT_ENDED) != 0) {
                    onEnded?.invoke()
                }
                if ((events and PlaybackNative.EVENT_ERROR) != 0) {
                    val message = runCatching { n.nativeTakeError(h) }.getOrNull()
                        ?: "PLAYBACK_INVALID: playback failed"
                    onError?.invoke(message)
                }
            } catch (e: Exception) {
                onError?.invoke(e.message ?: e.javaClass.simpleName)
            }
            synchronized(stateLock) {
                if (!released && session == h) {
                    // A paused video only has news after a command.
                    val busy = isPlaying || seeking
                    mainHandler.postDelayed(this, if (busy) POLL_MS else IDLE_POLL_MS)
                }
            }
        }
    }

    init {
        setBackgroundColor(Color.BLACK)
        surfaceView.layoutParams = LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.MATCH_PARENT,
            Gravity.CENTER,
        )
        surfaceView.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                attachSurface(holder)
            }

            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                attachSurface(holder)
            }

            override fun surfaceDestroyed(holder: SurfaceHolder) {
                synchronized(stateLock) {
                    val h = session
                    val n = native
                    if (h != 0L && n != null && !released) {
                        try {
                            n.nativeSetSurface(h, null)
                        } catch (_: Exception) {
                            // Session already gone.
                        }
                    }
                }
            }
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

    private fun attachSurface(holder: SurfaceHolder) {
        val surface = holder.surface
        if (!surface.isValid) return
        synchronized(stateLock) {
            val h = session
            val n = native
            if (h == 0L || n == null || released) return
            try {
                n.nativeSetSurface(h, surface)
            } catch (e: Exception) {
                onError?.invoke(e.message ?: e.javaClass.simpleName)
            }
        }
    }

    /**
     * Takes ownership of [playerHandle] (opened via [PlaybackNative])
     * and starts the native playback session.  When [playNow] is false
     * the first frame is decoded and shown paused (neighbour pager pages).
     */
    fun start(
        native: PlaybackNative,
        playerHandle: Long,
        mediaInfo: PlaybackInfo,
        playNow: Boolean,
        loop: Boolean = true,
    ) {
        releaseInternal()
        synchronized(stateLock) {
            released = false
            this.native = native
            info = mediaInfo
            loopVideo = loop
            pausedBySystem = false
            seeking = false
            isPlaying = playNow
            val surface = surfaceView.holder.surface.takeIf { it.isValid }
            val created = try {
                native.nativeStart(playerHandle, surface, playNow, loop)
            } catch (e: Exception) {
                isPlaying = false
                onError?.invoke(e.message ?: e.javaClass.simpleName)
                0L
            }
            session = created
            if (created == 0L) {
                this.native = null
                return
            }
            runCatching { native.nativeSetHdrTypes(created, screenHdrTypes(context)) }
            val packed = runCatching { native.nativeDisplaySize(created) }.getOrDefault(0L)
            val displayWidth = (packed ushr 32).toInt()
            val displayHeight = (packed and 0xFFFF_FFFFL).toInt()
            if (displayWidth > 0 && displayHeight > 0) {
                surfaceView.setAspect(displayWidth.toFloat() / displayHeight.toFloat())
            }
            mainHandler.removeCallbacks(pollRunnable)
            mainHandler.post(pollRunnable)
        }
    }

    fun pause() {
        pausedBySystem = false
        synchronized(stateLock) {
            if (isPlaying) {
                isPlaying = false
                pauseNative()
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
                    pauseNative()
                    updatePlayGlyph()
                }
            }
        }
    }

    private fun pauseNative() {
        val h = session
        val n = native
        if (h != 0L && n != null && !released) {
            try {
                n.nativePause(h)
            } catch (_: Exception) {
                // Session already gone.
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
            if (!isPlaying && session != 0L && !released) {
                val h = session
                val n = native
                if (n != null) {
                    try {
                        n.nativePlay(h)
                        isPlaying = true
                        pollSoon()
                        updatePlayGlyph()
                    } catch (e: Exception) {
                        onError?.invoke(e.message ?: e.javaClass.simpleName)
                    }
                }
            }
        }
    }

    fun togglePlay() {
        if (isPlaying) pause() else resume()
    }

    /** Looks for news now, and not only when the next look is due. */
    private fun pollSoon() {
        mainHandler.removeCallbacks(pollRunnable)
        mainHandler.postDelayed(pollRunnable, POLL_MS)
    }

    private var resumeAfterScrub = false

    /**
     * The user takes the playhead: the video stops, and shows the picture at
     * each [seekTo] until [endScrub].  When they come faster than pictures can
     * be decoded, the player skips to the last one.
     */
    fun beginScrub() {
        resumeAfterScrub = isPlaying
        pause()
        seeking = true
    }

    fun endScrub(ptsNs: Long) {
        seekTo(ptsNs)
        seeking = false
        if (resumeAfterScrub) resume()
        resumeAfterScrub = false
    }

    /** Seeks the native player; safe to call from the UI thread. */
    fun seekTo(ptsNs: Long) {
        val target = max(0L, ptsNs)
        synchronized(stateLock) {
            val h = session
            val n = native
            if (h == 0L || n == null || released) return
            try {
                n.nativeSeek(h, target)
                pollSoon()
            } catch (_: Exception) {
                // Session already gone.
            }
        }
    }

    /**
     * Applies the editor render config (colour look, geometry, trim range,
     * preview cap).  Returns false when the session is not running or the
     * native side rejected the config.
     */
    fun setRender(config: ByteArray): Boolean {
        synchronized(stateLock) {
            val h = session
            val n = native
            if (h == 0L || n == null || released) return false
            return try {
                pollSoon()
                n.nativeSetRender(h, config)
            } catch (e: Exception) {
                onError?.invoke(e.message ?: e.javaClass.simpleName)
                false
            }
        }
    }

    /** Preview audio gain (0 mutes). */
    fun setVolume(gain: Float) {
        muted = gain <= 0f
        updateAudioFocus()
        synchronized(stateLock) {
            val h = session
            val n = native
            if (h == 0L || n == null || released) return
            try {
                n.nativeSetVolume(h, gain)
            } catch (_: Exception) {
                // Session already gone.
            }
        }
    }

    /**
     * Restricts playback/looping to `[startNs, endNs)`; [endNs] 0 means the
     * end of the media.
     */
    fun setTrim(startNs: Long, endNs: Long) {
        synchronized(stateLock) {
            val h = session
            val n = native
            if (h == 0L || n == null || released) return
            try {
                n.nativeSetTrim(h, max(0L, startNs), max(0L, endNs))
            } catch (_: Exception) {
                // Session already gone.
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

    /** Stops the playback thread, closes the native session, frees resources. */
    fun release() {
        releaseInternal()
    }

    override fun onDetachedFromWindow() {
        releaseInternal()
        super.onDetachedFromWindow()
    }

    private fun releaseInternal() {
        val h: Long
        val n: PlaybackNative?
        synchronized(stateLock) {
            released = true
            h = session
            n = native
            session = 0L
            native = null
            isPlaying = false
            info = null
            seeking = false
            pausedBySystem = false
        }
        mainHandler.removeCallbacks(pollRunnable)
        if (h != 0L && n != null) {
            try {
                n.nativeRelease(h)
            } catch (_: Exception) {
                // Already gone.
            }
        }
    }

    private fun updatePlayGlyph() {
        val playing = isPlaying
        mainHandler.post { onPlayStateChanged?.invoke(playing) }
    }

    /** SurfaceView fitted to the video aspect ratio, centered by the parent. */
    private class AspectSurfaceView(context: Context) : SurfaceView(context) {
        private var aspect = 0f

        fun setAspect(value: Float) {
            if (value > 0f && value != aspect) {
                aspect = value
                requestLayout()
            }
        }

        override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
            val availableWidth = MeasureSpec.getSize(widthMeasureSpec)
            val availableHeight = MeasureSpec.getSize(heightMeasureSpec)
            if (aspect <= 0f || availableWidth <= 0 || availableHeight <= 0) {
                setMeasuredDimension(availableWidth, availableHeight)
                return
            }
            val availableAspect = availableWidth.toFloat() / availableHeight.toFloat()
            if (availableAspect > aspect) {
                val width = (availableHeight * aspect).roundToInt().coerceAtLeast(1)
                setMeasuredDimension(width, availableHeight)
            } else {
                val height = (availableWidth / aspect).roundToInt().coerceAtLeast(1)
                setMeasuredDimension(availableWidth, height)
            }
        }
    }

    companion object {
        private const val POLL_MS = 33L
        private const val IDLE_POLL_MS = 250L
    }
}
