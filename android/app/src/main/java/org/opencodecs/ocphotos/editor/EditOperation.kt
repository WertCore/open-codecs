package org.opencodecs.ocphotos.editor

/**
 * The photo-editing toolbox's model: one tool, one setting, one
 * render.  Every operation is a pure function over a bitmap (the
 * [EditEngine] applies them on a worker thread), so the UI only
 * holds the selected tool and its parameter value.
 *
 * Framework-only: no RenderScript, no GPU shader, no dependency.
 */
enum class EditTool(val label: String, val min: Float, val max: Float, val defaultValue: Float) {
    /** Exposure: multiplies every channel by 2^stops. */
    EXPOSURE("Exposure", -2f, 2f, 0f),

    /** Brightness: linear offset in the 0..1 range. */
    BRIGHTNESS("Brightness", -0.4f, 0.4f, 0f),

    /** Contrast around mid-grey. */
    CONTRAST("Contrast", -0.5f, 0.5f, 0f),

    /** Saturation: 0 = grey, 1 = normal, 2 = vivid. */
    SATURATION("Saturation", 0f, 2f, 1f),

    /** Warmth: positive warms (more red, less blue), negative cools. */
    WARMTH("Warmth", -0.5f, 0.5f, 0f),

    /** Filter presets: value indexes [FILTER_NAMES]. */
    FILTER("Filter", 0f, 4f, 0f),

    /** Rotate in 90-degree steps; value is the quarter turns to apply. */
    ROTATE("Rotate", 0f, 3f, 0f),

    /** Flip: value 1 mirrors horizontally, 2 vertically. */
    FLIP("Flip", 0f, 2f, 0f);

    /** True when the slider snaps to whole numbers (filters, rotate, flip). */
    val isDiscrete: Boolean get() = this == FILTER || this == ROTATE || this == FLIP

    /** The label shown for a value, e.g. "+0.5" or "Monochrome". */
    fun valueLabel(value: Float): String = when (this) {
        FILTER -> FILTER_NAMES.getOrElse(value.toInt()) { FILTER_NAMES[0] }
        ROTATE -> "${value.toInt() * 90} deg"
        FLIP -> if (value.toInt() == 1) "Horizontal" else if (value.toInt() == 2) "Vertical" else "None"
        else -> String.format(java.util.Locale.US, "%+.2f", value)
    }

    /** True when [value] is the neutral setting (the tool does nothing). */
    fun isNeutral(value: Float): Boolean = kotlin.math.abs(value - defaultValue) < 0.0001f

    companion object {
        /** Filter preset names, parallel to [EditEngine]'s filter cases. */
        val FILTER_NAMES = listOf("Original", "Mono", "Sepia", "Vivid", "Cool")
    }
}
