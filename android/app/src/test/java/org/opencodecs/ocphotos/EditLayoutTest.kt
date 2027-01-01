package org.opencodecs.ocphotos

import org.junit.Assert.assertEquals
import org.junit.Test
import org.opencodecs.ocphotos.editor.CropAspect
import org.opencodecs.ocphotos.editor.EditLayout
import org.opencodecs.ocphotos.editor.EditState
import java.nio.ByteBuffer

class EditLayoutTest {
    private fun source(state: EditState, u: Float, v: Float, width: Int = 400, height: Int = 300): Pair<Float, Float> {
        val p = EditLayout.of(state, width, height).place()
        return p[0] * u + p[1] * v + p[2] to p[3] * u + p[4] * v + p[5]
    }

    private fun check(state: EditState, u: Float, v: Float, x: Float, y: Float) {
        val (foundX, foundY) = source(state, u, v)
        assertEquals("$state", x, foundX, 1e-5f)
        assertEquals("$state", y, foundY, 1e-5f)
    }

    @Test
    fun placesOfTurnsAndMirrors() {
        check(EditState(), 0.2f, 0.7f, 0.2f, 0.7f)
        // The top left corner was at the bottom left before a turn to the right.
        check(EditState(quarterTurns = 1), 0f, 0f, 0f, 1f)
        check(EditState(quarterTurns = 1), 1f, 0f, 0f, 0f)
        check(EditState(quarterTurns = 2), 0.1f, 0.2f, 0.9f, 0.8f)
        check(EditState(quarterTurns = -1), 0f, 0f, 1f, 0f)
        check(EditState(flipHorizontal = true), 0.1f, 0.2f, 0.9f, 0.2f)
        // Mirrored first, then turned.
        check(EditState(flipHorizontal = true, quarterTurns = 1), 0f, 0f, 1f, 1f)
    }

    @Test
    fun placesOfCuts() {
        val square = EditState(aspect = CropAspect.SQUARE)
        val layout = EditLayout.of(square, 400, 300)
        assertEquals(300 to 300, layout.outWidth to layout.outHeight)
        check(square, 0f, 0f, 0.125f, 0f)
        check(square, 1f, 1f, 0.875f, 1f)
    }

    @Test
    fun aStraightenedPictureHasNoPlaceOutsideOfTheOriginal() {
        for (degrees in listOf(-45f, -12f, 3f, 45f)) {
            for (turns in 0..3) {
                val state = EditState(straightenDeg = degrees, quarterTurns = turns)
                assertEquals(0.5f, source(state, 0.5f, 0.5f).first, 1e-5f)
                for ((u, v) in listOf(0f to 0f, 1f to 0f, 0f to 1f, 1f to 1f)) {
                    val (x, y) = source(state, u, v)
                    assert(x in -1e-3f..1.001f && y in -1e-3f..1.001f) { "$state: $x $y" }
                }
            }
        }
    }

    @Test
    fun theNativeCodeGetsLookPlaceAndOrientation() {
        val packed = PhotoEdit(EditState(quarterTurns = 2), 400, 300).pack(6)
        assertEquals(VideoEditConfig.CONFIG_LEN + 25, packed.size)
        assertEquals(-1f, ByteBuffer.wrap(packed).getFloat(VideoEditConfig.CONFIG_LEN), 1e-6f)
        assertEquals(6, packed.last().toInt())
    }
}
