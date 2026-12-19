package org.opencodecs.ocphotos.editor

import java.util.Locale
import kotlin.math.abs

/**
 * Models for the iPhone-Photos-style edit screen:
 *
 *  - [EditTool]    the three round buttons in the bottom tool strip
 *  - [Adjustment]  the Adjust carousel's parameters
 *  - [PhotoFilter] the Filters carousel's presets
 *  - [CropAspect]  the Crop tool's aspect ratios
 *  - [EditState]   one immutable snapshot of everything being edited
 *
 * Framework-only: no RenderScript, no GPU shader, no dependency.
 */
enum class EditTool(val label: String) {
    ADJUST("Adjust"),
    FILTERS("Filters"),
    CROP("Crop"),
}

/** Adjust tool parameters in iPhone Photos order, each -1..1 (Exposure in EV). */
enum class Adjustment(val label: String, val min: Float, val max: Float) {
    EXPOSURE("Exposure", -2f, 2f),
    BRILLIANCE("Brilliance", -1f, 1f),
    HIGHLIGHTS("Highlights", -1f, 1f),
    SHADOWS("Shadows", -1f, 1f),
    CONTRAST("Contrast", -1f, 1f),
    BRIGHTNESS("Brightness", -1f, 1f),
    BLACK_POINT("Black Point", -1f, 1f),
    SATURATION("Saturation", -1f, 1f),
    VIBRANCE("Vibrance", -1f, 1f),
    WARMTH("Warmth", -1f, 1f),
    TINT("Tint", -1f, 1f),
    SHARPNESS("Sharpness", -1f, 1f),
    VIGNETTE("Vignette", -1f, 1f);

    val defaultValue: Float get() = 0f

    /** The value readout under/above the slider, e.g. "+0.40" or "0.00". */
    fun valueLabel(value: Float): String =
        if (isNeutral(value)) "0.00" else String.format(Locale.US, "%+.2f", value)

    companion object {
        const val NEUTRAL_EPSILON = 0.005f
        fun isNeutral(value: Float): Boolean = abs(value) < NEUTRAL_EPSILON
    }
}

/** iPhone Photos filter presets, left to right in the Filters carousel. */
enum class PhotoFilter(val label: String) {
    ORIGINAL("Original"),
    VIBRANT("Vibrant"),
    WARM("Warm"),
    COOL("Cool"),
    MONO("Mono"),
    SILVERTONE("Silvertone"),
    NOIR("Noir"),
    DRAMATIC("Dramatic"),
    DRAMATIC_WARM("Dramatic Warm"),
    DRAMATIC_COOL("Dramatic Cool"),
}

/** Crop tool aspect presets; [ratio] is width / height or null for "as shot". */
enum class CropAspect(val label: String, val ratio: Float?) {
    ORIGINAL("Original", null),
    SQUARE("Square", 1f),
    RATIO_16_9("16:9", 16f / 9f),
    RATIO_4_3("4:3", 4f / 3f),
    RATIO_3_2("3:2", 3f / 2f),
}

/** Immutable snapshot of an edit session. */
data class EditState(
    val adjustments: Map<Adjustment, Float> = emptyMap(),
    val filter: PhotoFilter = PhotoFilter.ORIGINAL,
    val filterIntensity: Float = 1f,
    val quarterTurns: Int = 0,
    val flipHorizontal: Boolean = false,
    val straightenDeg: Float = 0f,
    val aspect: CropAspect = CropAspect.ORIGINAL,
) {
    fun adjustment(a: Adjustment): Float = adjustments[a] ?: a.defaultValue

    fun withAdjustment(a: Adjustment, value: Float): EditState =
        copy(adjustments = adjustments + (a to value))

    /** True when the state renders identically to the untouched photo. */
    val isNeutral: Boolean
        get() = adjustments.values.none { !Adjustment.isNeutral(it) } &&
            filter == PhotoFilter.ORIGINAL &&
            ((quarterTurns % 4) + 4) % 4 == 0 &&
            !flipHorizontal &&
            abs(straightenDeg) < 0.05f &&
            aspect == CropAspect.ORIGINAL

    /** True when at least one adjustment or a filter changes pixel colours. */
    val hasColorWork: Boolean
        get() = adjustments.values.any { !Adjustment.isNeutral(it) } || filter != PhotoFilter.ORIGINAL

    /** True when rotation, flip, straighten or aspect crop changes geometry. */
    val hasGeometryWork: Boolean
        get() = ((quarterTurns % 4) + 4) % 4 != 0 ||
            flipHorizontal ||
            abs(straightenDeg) >= 0.05f ||
            aspect != CropAspect.ORIGINAL
}
