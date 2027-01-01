package org.opencodecs.ocphotos

import org.junit.Assert.assertEquals
import org.junit.Test

class HdrTypesTest {
    @Test
    fun typesOfScreensBecomeCurves() {
        assertEquals(0, hdrTypeBits(intArrayOf()))
        // Dolby Vision alone shows neither.
        assertEquals(0, hdrTypeBits(intArrayOf(1)))
        assertEquals(1, hdrTypeBits(intArrayOf(2)))
        assertEquals(2, hdrTypeBits(intArrayOf(3)))
        assertEquals(1, hdrTypeBits(intArrayOf(4)))
        assertEquals(3, hdrTypeBits(intArrayOf(1, 2, 3, 4)))
    }
}
