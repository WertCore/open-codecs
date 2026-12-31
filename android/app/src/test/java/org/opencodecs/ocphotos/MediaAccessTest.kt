package org.opencodecs.ocphotos

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.IOException
import java.nio.file.Files

class MediaAccessTest {
    @get:Rule
    val folder = TemporaryFolder()

    @Test
    fun onlySharedStorageIsOpen() {
        val shared = folder.newFolder("shared")
        val own = File(shared, "Android/data/app").apply { mkdirs() }
        val data = folder.newFolder("data")
        val secret = File(data, "settings.xml").apply { writeText("secret") }
        val photo = File(shared, "photo.jpg").apply { writeText("photo") }
        val link = File(shared, "link.jpg")
        Files.createSymbolicLink(link.toPath(), secret.toPath())
        fun open(file: File) = MediaAccess.isInside(file, listOf(shared), listOf(own, data))

        assertTrue(open(photo))
        assertTrue(open(File(shared, "a/../photo.jpg")))
        assertFalse(open(secret))
        assertFalse(open(link))
        assertFalse(open(File(shared, "../data/settings.xml")))
        assertFalse(open(File(own, "files/a.jpg")))
        // A name that only starts like the directory.
        assertFalse(open(File(shared.path + "-other", "a.jpg")))
    }

    private fun bytes(text: String) = text.toByteArray(Charsets.ISO_8859_1)

    @Test
    fun onlyMediaIsCopied() {
        for (head in listOf(
            "\u00ff\u00d8\u00ff\u00e0", "\u0089PNG\r\n\u001a\n", "GIF89a", "RIFF1234WEBPVP8 ",
            "\u0000\u0000\u0000\u0018ftypheic", "\u001a\u0045\u00df\u00a3abcd",
        )) {
            assertTrue(head, looksLikeMedia(bytes(head)))
            val file = bytes(head + "the rest")
            assertArrayEquals(file, MediaAccess.requireMedia(file.inputStream()).readBytes())
        }
        for (head in listOf("", "<?xml version='1.0'?>", "SQLite format 3", "RIFF1234WAVE", "{}")) {
            assertFalse(head, looksLikeMedia(bytes(head)))
            assertThrows(IOException::class.java) { MediaAccess.requireMedia(bytes(head).inputStream()) }
        }
    }

    @Test
    fun theLocationNoticeErrsOnTheSafeSide() {
        assertEquals(LocationNotice.NONE, noticeOf(emptyList()))
        assertEquals(LocationNotice.NONE, noticeOf(listOf(false, false)))
        assertEquals(LocationNotice.POSSIBLE, noticeOf(listOf(false, null)))
        assertEquals(LocationNotice.INCLUDED, noticeOf(listOf(null, true, false)))
    }
}
