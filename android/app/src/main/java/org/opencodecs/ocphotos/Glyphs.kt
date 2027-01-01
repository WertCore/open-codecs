package org.opencodecs.ocphotos

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.view.View

/**
 * The icons of the app: one set, drawn for it on a grid of 24 units with 2 units
 * of space around and round lines of [LINE].  Characters from fonts look
 * different on every device, or are missing.
 *
 * A shape is text, with absolute coordinates:
 *
 *     M x y | L x y | H x | V y | C x1 y1 x2 y2 x y | Z     as in SVG
 *     O cx cy r                                             a circle
 *     R x y width height radius                             a rectangle
 *     A cx cy r start sweep                                 an arc, in degrees
 */
object Glyphs {
    const val LIBRARY = 0
    const val COLLECTIONS = 1
    const val SEARCH = 2
    const val HEART = 3
    const val CHECK = 4
    const val CLOSE = 5
    const val MORE = 6
    const val CAMERA = 7
    const val CHEVRON_RIGHT = 8
    const val SHARE = 9
    const val INFO = 10
    const val TRASH = 11
    const val PLAY = 12
    const val EDIT = 13
    const val ADJUST = 14
    const val FILTERS = 15
    const val CROP = 16
    const val ROTATE_LEFT = 17
    const val FLIP = 18
    const val PAUSE = 19
    const val CHEVRON_LEFT = 20
    const val SPEAKER = 21
    const val SPEAKER_MUTE = 22
    const val VIDEO = 23
    const val AUDIO_MIX = 24
    const val MENU = 25
    const val MOTION = 26
    const val FOLDER = 27

    /** Width of lines, in units of the grid. */
    const val LINE = 1.8f

    /** [line] and [solid] together, or [filled] in their place for a selected state. */
    private class Shape(val line: String = "", val solid: String = "", val filled: String? = null)

    private const val CONE = "M3.2 9.9 C3.2 9.2 3.7 8.7 4.4 8.7 H7 L10.9 5.3 C11.6 4.7 12.6 5.2 12.6 6.1 V17.9 " +
        "C12.6 18.8 11.6 19.3 10.9 18.7 L7 15.3 H4.4 C3.7 15.3 3.2 14.8 3.2 14.1 Z"
    private const val HEART_SHAPE = "M12 20.2 C5.7 15.9 3 12.6 3 9 C3 6.3 5.1 4.3 7.7 4.3 C9.4 4.3 11 5.2 12 6.7 " +
        "C13 5.2 14.6 4.3 16.3 4.3 C18.9 4.3 21 6.3 21 9 C21 12.6 18.3 15.9 12 20.2 Z"

    private val shapes = mapOf(
        LIBRARY to Shape(
            line = "R 3 4.5 18 15 3.4 M3.4 16.4 L7.9 12.3 C8.6 11.7 9.5 11.7 10.2 12.3 L13.2 15 " +
                "L14.7 13.7 C15.4 13.1 16.3 13.1 17 13.7 L20.6 16.9",
            solid = "O 15.9 9.1 1.5",
            filled = "M6.6 3.6 H17.4 C19.9 3.6 21.9 5.6 21.9 8.1 V15.6 L18.2 12.3 C16.8 11.1 14.9 11.1 13.5 12.3 " +
                "L13.2 12.6 L11.4 11 C10 9.8 8.1 9.8 6.7 11 L2.1 15.1 V8.1 C2.1 5.6 4.1 3.6 6.6 3.6 Z " +
                "M2.2 17.3 L7.9 12.3 C8.6 11.7 9.5 11.7 10.2 12.3 L13.2 15 L14.7 13.7 C15.4 13.1 16.3 13.1 17 13.7 " +
                "L21.7 17.8 C21.1 19.3 19.4 20.4 17.4 20.4 H6.6 C4.4 20.4 2.7 19.2 2.2 17.3 Z O 16.6 7.7 1.5",
        ),
        COLLECTIONS to Shape(
            line = "R 3.4 3.4 7 7 2 R 13.6 3.4 7 7 2 R 3.4 13.6 7 7 2 R 13.6 13.6 7 7 2",
            filled = "R 2.5 2.5 8.8 8.8 2.6 R 12.7 2.5 8.8 8.8 2.6 R 2.5 12.7 8.8 8.8 2.6 R 12.7 12.7 8.8 8.8 2.6",
        ),
        SEARCH to Shape(line = "O 10.6 10.6 6.6 M15.5 15.5 L20.4 20.4"),
        HEART to Shape(line = HEART_SHAPE, filled = HEART_SHAPE),
        CHECK to Shape(line = "M5 12.8 L9.7 17.5 L19 7"),
        CLOSE to Shape(line = "M6 6 L18 18 M18 6 L6 18"),
        MORE to Shape(solid = "O 5.4 12 1.7 O 12 12 1.7 O 18.6 12 1.7"),
        CAMERA to Shape(
            line = "M5.6 7.3 H7.2 C7.8 7.3 8.4 7 8.8 6.4 L9.4 5.5 C9.7 5 10.3 4.7 10.9 4.7 H13.1 C13.7 4.7 14.3 5 14.6 5.5 " +
                "L15.2 6.4 C15.6 7 16.2 7.3 16.8 7.3 H18.4 C19.8 7.3 21 8.5 21 9.9 V16.6 C21 18 19.8 19.2 18.4 19.2 " +
                "H5.6 C4.2 19.2 3 18 3 16.6 V9.9 C3 8.5 4.2 7.3 5.6 7.3 Z O 12 12.9 3.4",
        ),
        CHEVRON_RIGHT to Shape(line = "M9 5 L16 12 L9 19"),
        CHEVRON_LEFT to Shape(line = "M15 5 L8 12 L15 19"),
        SHARE to Shape(
            line = "M12 15 V3.4 M7.6 7.6 L12 3.2 L16.4 7.6 " +
                "M5.2 11.4 V17.8 C5.2 19.4 6.5 20.7 8.1 20.7 H15.9 C17.5 20.7 18.8 19.4 18.8 17.8 V11.4",
        ),
        INFO to Shape(line = "O 12 12 9 M12 11.4 V16.4", solid = "O 12 7.9 1.2"),
        TRASH to Shape(
            line = "M3.8 6.4 H20.2 M8.9 6.2 V5 C8.9 4 9.7 3.2 10.7 3.2 H13.3 C14.3 3.2 15.1 4 15.1 5 V6.2 " +
                "M5.8 6.6 L6.6 18.4 C6.7 19.8 7.8 20.8 9.2 20.8 H14.8 C16.2 20.8 17.3 19.8 17.4 18.4 L18.2 6.6 " +
                "M10 10.6 V16.6 M14 10.6 V16.6",
        ),
        PLAY to Shape(
            solid = "M6.8 5.7 C6.8 4.3 8.3 3.5 9.5 4.2 L19.6 10.4 C20.8 11.1 20.8 12.9 19.6 13.6 L9.5 19.8 " +
                "C8.3 20.5 6.8 19.7 6.8 18.3 Z",
        ),
        PAUSE to Shape(solid = "R 5.9 4.2 4.4 15.6 1.4 R 13.7 4.2 4.4 15.6 1.4"),
        EDIT to Shape(
            line = "M3.2 6 H6.2 M11 6 H20.8 O 8.6 6 2.4 M3.2 12 H13 M17.8 12 H20.8 O 15.4 12 2.4 " +
                "M3.2 18 H6.2 M11 18 H20.8 O 8.6 18 2.4",
        ),
        ADJUST to Shape(line = "O 12 12 9", solid = "A 12 12 5.8 -90 180 Z"),
        FILTERS to Shape(line = "O 12 8.4 5.2 O 7.9 15.4 5.2 O 16.1 15.4 5.2"),
        CROP to Shape(line = "M7 2.8 V14.4 C7 15.8 8.2 17 9.6 17 H21.2 M2.8 7 H14.4 C15.8 7 17 8.2 17 9.6 V21.2"),
        ROTATE_LEFT to Shape(line = "A 12 12.8 7.8 212 300 M4.8 3.6 V8.7 H9.9"),
        FLIP to Shape(line = "M12 3 V21 M15.6 7 V17 H20.8 Z M8.4 7 V17 H3.2 Z", solid = "M8.4 7 V17 H3.2 Z"),
        SPEAKER to Shape(line = "A 11.8 12 4.6 -40 80 A 11.8 12 8.6 -43 86", solid = CONE),
        SPEAKER_MUTE to Shape(line = "M16.2 9.4 L21.2 14.6 M21.2 9.4 L16.2 14.6", solid = CONE),
        VIDEO to Shape(
            line = "R 2.9 6 12.6 12 3 M15.8 10.8 L19.4 8.3 C20.2 7.7 21.2 8.3 21.2 9.2 V14.8 C21.2 15.7 20.2 16.3 19.4 15.7 L15.8 13.2",
        ),
        AUDIO_MIX to Shape(line = "M4 10.4 V13.6 M8 7 V17 M12 3.8 V20.2 M16 7.6 V16.4 M20 10.4 V13.6"),
        MENU to Shape(line = "M3.8 6.5 H20.2 M3.8 12 H20.2 M3.8 17.5 H20.2"),
        MOTION to Shape(line = "O 14 12 7.1 A 14 12 10.9 128 104", solid = "M12.1 9.2 L16.8 12 L12.1 14.8 Z"),
        FOLDER to Shape(
            line = "M3 8 V16.8 C3 18.3 4.2 19.5 5.7 19.5 H18.3 C19.8 19.5 21 18.3 21 16.8 V9.9 C21 8.4 19.8 7.2 18.3 7.2 " +
                "H12.6 L10.7 5.2 C10.3 4.7 9.7 4.5 9.1 4.5 H5.7 C4.2 4.5 3 5.7 3 7.2 Z",
        ),
    )

    private class Drawing(val line: Path?, val solid: Path?)

    /** What was drawn before, by glyph and state.  Used on the main thread. */
    private val drawings = HashMap<Int, Drawing>()

    private fun drawing(which: Int, filled: Boolean): Drawing = drawings.getOrPut(which * 2 + if (filled) 1 else 0) {
        val shape = shapes[which] ?: Shape()
        fun path(text: String) = if (text.isEmpty()) null else pathOf(text)
        if (filled && shape.filled != null) {
            // Shapes inside of others are holes.
            Drawing(null, pathOf(shape.filled).apply { fillType = Path.FillType.EVEN_ODD })
        } else {
            Drawing(path(shape.line), path(shape.solid))
        }
    }

    /** Draws the largest square glyph in the middle of [width] x [height]. */
    fun draw(canvas: Canvas, width: Int, height: Int, which: Int, filled: Boolean, paint: Paint) {
        val size = minOf(width, height)
        val drawing = drawing(which, filled)
        canvas.save()
        canvas.translate((width - size) / 2f, (height - size) / 2f)
        canvas.scale(size / 24f, size / 24f)
        drawing.solid?.let {
            paint.style = Paint.Style.FILL
            canvas.drawPath(it, paint)
        }
        drawing.line?.let {
            paint.style = Paint.Style.STROKE
            paint.strokeWidth = LINE
            canvas.drawPath(it, paint)
        }
        canvas.restore()
    }

    private fun pathOf(text: String): Path {
        val path = Path()
        val words = text.split(' ')
        var at = 0
        var x = 0f
        var y = 0f
        fun number() = words[at++].toFloat()
        while (at < words.size) {
            val word = words[at++]
            // The first number follows the letter of M, L, H, V and C at once.
            val command = word[0]
            val first = if (word.length > 1) word.substring(1).toFloat() else 0f
            when (command) {
                'M' -> { x = first; y = number(); path.moveTo(x, y) }
                'L' -> { x = first; y = number(); path.lineTo(x, y) }
                'H' -> { x = first; path.lineTo(x, y) }
                'V' -> { y = first; path.lineTo(x, y) }
                'C' -> {
                    val (y1, x2, y2) = floatArrayOf(number(), number(), number())
                    x = number()
                    y = number()
                    path.cubicTo(first, y1, x2, y2, x, y)
                }
                'Z' -> path.close()
                'O' -> path.addCircle(number(), number(), number(), Path.Direction.CW)
                'R' -> {
                    val (left, top) = floatArrayOf(number(), number())
                    val box = RectF(left, top, left + number(), top + number())
                    val radius = number()
                    path.addRoundRect(box, radius, radius, Path.Direction.CW)
                }
                'A' -> {
                    val (cx, cy, r) = floatArrayOf(number(), number(), number())
                    path.arcTo(RectF(cx - r, cy - r, cx + r, cy + r), number(), number(), true)
                }
                else -> throw IllegalArgumentException("unknown command $word")
            }
        }
        return path
    }
}

/** One of the [Glyphs] as a view. */
class GlyphView(context: Context, which: Int) : View(context) {
    var which: Int = which
        set(value) {
            field = value
            invalidate()
        }
    var color: Int = 0
        set(value) {
            field = value
            invalidate()
        }

    /** The solid version, for what is selected; only some glyphs have one. */
    var filled: Boolean = false
        set(value) {
            field = value
            invalidate()
        }

    /** A dark edge, for glyphs right on a photo. */
    var shadow: Boolean = false
        set(value) {
            field = value
            // Units of the grid.
            if (value) paint.setShadowLayer(1.6f, 0f, 0.4f, 0x99000000.toInt()) else paint.clearShadowLayer()
            invalidate()
        }

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        paint.color = color
        // These point forward or back in the direction of reading.
        if (layoutDirection == LAYOUT_DIRECTION_RTL && (which == Glyphs.CHEVRON_LEFT || which == Glyphs.CHEVRON_RIGHT)) {
            canvas.scale(-1f, 1f, width / 2f, 0f)
        }
        Glyphs.draw(canvas, width, height, which, filled, paint)
    }
}
