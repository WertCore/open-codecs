package org.opencodecs.heicviewer

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors

/**
 * HEIC viewer: decodes iPhone `.heic`/`.heif` stills with the Rust
 * `oc-heif` decoder (via JNI) regardless of device MediaCodec support.
 *
 * Entry points: launcher, `ACTION_VIEW` ("Open with"), `ACTION_SEND`
 * ("Share to"), and the in-app Storage Access Framework picker.
 * Orientation is applied by the decoder (`irot`/`imir`/`clap`); this
 * activity deliberately does not apply EXIF rotation on top.
 */
class MainActivity : Activity() {

    private val native = HeicNative()
    private val executor = Executors.newSingleThreadExecutor()

    private lateinit var imageView: ZoomableImageView
    private lateinit var statusView: TextView
    private lateinit var progressView: ProgressBar
    private lateinit var dimensionsView: TextView
    private lateinit var shareButton: Button
    private lateinit var zoomInButton: Button
    private lateinit var zoomOutButton: Button
    private lateinit var zoomResetButton: Button

    private var currentBitmap: Bitmap? = null
    private var currentUri: Uri? = null

    @Volatile
    private var loadGeneration = 0

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildUi()
        val restored = savedInstanceState?.getString(KEY_URI)?.let { Uri.parse(it) }
        when {
            restored != null -> load(restored)
            else -> handleIntent(intent)
        }
        if (restored == null && intent?.data == null && currentBitmap == null) {
            showStatus(getString(R.string.no_image_title) + "\n" + getString(R.string.no_image_body))
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIntent(intent)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        currentUri?.let { outState.putString(KEY_URI, it.toString()) }
    }

    override fun onDestroy() {
        executor.shutdownNow()
        super.onDestroy()
    }

    // ------------------------------------------------------------------
    // UI construction (programmatic: no layout XML to keep in sync)

    private fun buildUi() {
        val root = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }

        imageView = ZoomableImageView(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
            contentDescription = getString(R.string.image_description)
        }
        root.addView(imageView)

        progressView = ProgressBar(this).apply {
            visibility = View.GONE
            contentDescription = getString(R.string.loading)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.CENTER,
            )
        }
        root.addView(progressView)

        statusView = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 16f
            gravity = Gravity.CENTER
            setPadding(dp(24), dp(24), dp(24), dp(24))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.CENTER,
            )
        }
        root.addView(statusView)

        val topBar = toolbar(Gravity.TOP)
        val openButton = toolbarButton(getString(R.string.open_image)) { openPicker() }
        val share = toolbarButton(getString(R.string.share_png)) { shareAsPng() }
        shareButton = share
        dimensionsView = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 13f
        }
        topBar.addView(openButton)
        topBar.addView(share)
        topBar.addView(dimensionsView)
        root.addView(topBar)

        val bottomBar = toolbar(Gravity.BOTTOM)
        bottomBar.gravity = Gravity.CENTER_HORIZONTAL
        zoomOutButton = toolbarButton("−").apply {
            contentDescription = getString(R.string.zoom_out)
            setOnClickListener { imageView.zoomBy(1f / 1.5f) }
        }
        zoomResetButton = toolbarButton(getString(R.string.zoom_reset)) {
            imageView.resetZoom()
        }
        zoomInButton = toolbarButton("+").apply {
            contentDescription = getString(R.string.zoom_in)
            setOnClickListener { imageView.zoomBy(1.5f) }
        }
        bottomBar.addView(zoomOutButton)
        bottomBar.addView(zoomResetButton)
        bottomBar.addView(zoomInButton)
        root.addView(bottomBar)

        setContentView(root)
        updateControlsEnabled()
    }

    private fun toolbar(gravity: Int): LinearLayout {
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(0xAA000000.toInt())
            setPadding(dp(8), dp(8), dp(8), dp(8))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                gravity,
            )
        }
        return bar
    }

    private fun toolbarButton(text: String, onClick: () -> Unit = {}): Button {
        return Button(this).apply {
            this.text = text
            setTextColor(Color.WHITE)
            textSize = 14f
            minimumHeight = dp(48)
            setBackgroundColor(Color.TRANSPARENT)
            setOnClickListener { onClick() }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(8) }
        }
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    // ------------------------------------------------------------------
    // Opening images

    private fun handleIntent(intent: Intent?) {
        if (intent == null) return
        val uri: Uri? = when (intent.action) {
            Intent.ACTION_VIEW -> intent.data
            Intent.ACTION_SEND -> streamUri(intent)
            else -> null
        }
        if (uri != null) load(uri)
    }

    private fun streamUri(intent: Intent): Uri? {
        return if (Build.VERSION.SDK_INT >= 33) {
            intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra(Intent.EXTRA_STREAM) as? Uri
        }
    }

    private fun openPicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(
                Intent.EXTRA_MIME_TYPES,
                arrayOf("image/heic", "image/heif", "image/heif-sequence", "image/avif", "image/*"),
            )
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        @Suppress("DEPRECATION")
        startActivityForResult(intent, REQUEST_OPEN_DOCUMENT)
    }

    @Deprecated("Framework picker result; kept to avoid an AndroidX dependency")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQUEST_OPEN_DOCUMENT || resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        try {
            contentResolver.takePersistableUriPermission(
                uri,
                Intent.FLAG_GRANT_READ_URI_PERMISSION,
            )
        } catch (_: SecurityException) {
            // Sender did not offer a persistable grant; the image still
            // displays for this session.
        }
        load(uri)
    }

    // ------------------------------------------------------------------
    // Decoding

    private fun load(uri: Uri) {
        currentUri = uri
        val generation = ++loadGeneration
        statusView.visibility = View.GONE
        progressView.visibility = View.VISIBLE
        dimensionsView.text = ""
        executor.execute {
            var bitmap: Bitmap? = null
            var errorText: String? = null
            try {
                if (!HeicNative.libraryLoaded) {
                    errorText = getString(R.string.native_missing)
                } else {
                    val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() }
                        ?: throw HeicDecodeException("invalid", "Could not open the image Uri")
                    bitmap = native.decodeToBitmap(bytes)
                }
            } catch (e: HeicDecodeException) {
                errorText = errorMessageFor(e)
            } catch (e: UnsatisfiedLinkError) {
                errorText = getString(R.string.native_missing)
            } catch (e: Exception) {
                errorText = getString(R.string.invalid_file) + "\n" + (e.message ?: e.javaClass.simpleName)
            }
            val resultBitmap = bitmap
            val resultError = errorText
            runOnUiThread {
                if (generation != loadGeneration) return@runOnUiThread
                progressView.visibility = View.GONE
                if (resultBitmap != null) {
                    val old = currentBitmap
                    currentBitmap = resultBitmap
                    imageView.setPhoto(resultBitmap)
                    statusView.visibility = View.GONE
                    dimensionsView.text =
                        getString(R.string.dimensions, resultBitmap.width, resultBitmap.height)
                    old?.recycle()
                } else {
                    showStatus(resultError ?: getString(R.string.decode_failed))
                }
                updateControlsEnabled()
            }
        }
    }

    private fun errorMessageFor(e: HeicDecodeException): String {
        val heading = when (e.kind) {
            "brotli" -> getString(R.string.unsupported_brotli)
            "uncC-block" -> getString(R.string.unsupported_uncC_block)
            "mini-hdr" -> getString(R.string.unsupported_mini_hdr)
            "msf1-sequence" -> getString(R.string.unsupported_msf1_sequence)
            "icc" -> getString(R.string.unsupported_icc)
            "unsupported-feature" -> getString(R.string.unsupported_feature)
            else -> getString(R.string.invalid_file)
        }
        val detail = e.message?.takeIf { it.isNotBlank() }
        return if (detail != null) "$heading\n$detail" else heading
    }

    // ------------------------------------------------------------------
    // Sharing (PNG re-encode through the share-cache provider)

    private fun shareAsPng() {
        val bitmap = currentBitmap ?: return
        executor.execute {
            var uri: Uri? = null
            try {
                val dir = ShareCacheProvider.sharedDir(this)
                val file = File(dir, "shared.png")
                FileOutputStream(file).use { out ->
                    check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, out))
                }
                uri = ShareCacheProvider.uriFor(this, file)
            } catch (_: Exception) {
                uri = null
            }
            val shareUri = uri
            runOnUiThread {
                if (shareUri == null) {
                    Toast.makeText(this, getString(R.string.share_failed), Toast.LENGTH_SHORT).show()
                    return@runOnUiThread
                }
                val intent = Intent(Intent.ACTION_SEND).apply {
                    type = "image/png"
                    putExtra(Intent.EXTRA_STREAM, shareUri)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                startActivity(Intent.createChooser(intent, getString(R.string.share_png)))
            }
        }
    }

    // ------------------------------------------------------------------

    private fun showStatus(text: String) {
        statusView.text = text
        statusView.visibility = View.VISIBLE
    }

    private fun updateControlsEnabled() {
        val enabled = currentBitmap != null
        shareButton.isEnabled = enabled
        zoomInButton.isEnabled = enabled
        zoomOutButton.isEnabled = enabled
        zoomResetButton.isEnabled = enabled
    }

    private companion object {
        const val REQUEST_OPEN_DOCUMENT = 1001
        const val KEY_URI = "org.opencodecs.heicviewer.currentUri"
    }
}
