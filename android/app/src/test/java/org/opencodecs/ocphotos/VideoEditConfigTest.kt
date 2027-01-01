package org.opencodecs.ocphotos

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer

class VideoEditConfigTest {
    @Test
    fun theVolumeIsPartOfAnExport() {
        val bytes = VideoEditConfig(volume = 0.4f, trimEndNs = 7L).encode()
        assertEquals(VideoEditConfig.CONFIG_LEN, bytes.size)
        val buffer = ByteBuffer.wrap(bytes)
        assertEquals(7L, buffer.getLong(88))
        assertEquals(0.4f, buffer.getFloat(96), 0f)
        assertEquals(1f, ByteBuffer.wrap(VideoEditConfig(volume = 3f).encode()).getFloat(96), 0f)
    }

    @Test
    fun aVolumeOfOneHundredPercentIsNoChange() {
        assertFalse(VideoEditConfig().hasVolume)
        assertFalse(VideoEditConfig(volume = 1f).hasVolume)
        assertTrue(VideoEditConfig(volume = 0.99f).hasVolume)
        assertTrue(VideoEditConfig(volume = 0f).hasVolume)
        assertTrue(VideoEditConfig(mute = true).hasVolume)
    }
}
