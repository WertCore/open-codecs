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

    @Test
    fun anOpenFileMustNotBeAPrivateOne() {
        val shared = folder.newFolder("shared")
        val data = folder.newFolder("data")
        val secret = File(data, "settings.xml").apply { writeText("secret") }
        val link = File(shared, "link.jpg")
        Files.createSymbolicLink(link.toPath(), secret.toPath())
        fun private(target: String) = MediaAccess.leadsInto(target, listOf(data))

        assertFalse(private(File(shared, "photo.jpg").path))
        assertFalse(private(data.path + "-other/a.jpg"))
        assertTrue(private(secret.path))
        assertTrue(private(secret.path + " (deleted)"))
        assertTrue(private(link.path))
        // Not a file at all.
        assertTrue(private("pipe:[1234]"))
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

    @Test
    fun noLocationIsOnlySaidWhenItIsKnown() {
        val jpeg = "\u00ff\u00d8\u00ff\u00e1 pixels"
        val png = "\u0089PNG\r\n\u001a\n pixels"
        val webp = "RIFF1234WEBPVP8 "
        val heic = "\u0000\u0000\u0000\u0018ftypheic\u0000\u0000\u0000\u0000mif1heic"
        val avif = "\u0000\u0000\u0000\u0018ftypavif\u0000\u0000\u0000\u0000mif1miaf"
        val avifAsMif1 = "\u0000\u0000\u0000\u0018ftypmif1\u0000\u0000\u0000\u0000avifmiaf"
        // From which API level on "none" can be believed.
        for ((file, since) in listOf(jpeg to 26, heic to 28, png to 30, webp to 30, avif to 31, avifAsMif1 to 31)) {
            for (api in 26..36) {
                assertEquals("$file $api", if (api >= since) false else null, locationIn(bytes(file), api, false))
            }
            assertEquals(true, locationIn(bytes(file), 26, true))
            assertEquals(null, locationIn(bytes(file), 36, null))
            assertEquals(true, locationIn(bytes("$file<x:xmpmeta exif:GPSLatitude=\"52,3N\""), 36, false))
        }
        assertEquals(null, locationIn(bytes("GIF89a pixels"), 36, false))
        assertEquals(null, locationIn(ByteArray(0), 36, false))
        // XMP that cannot be searched, and some without a location.
        assertEquals(null, locationIn(bytes(png + "iTXtXML:com.adobe.xmp\u0000\u0001"), 36, false))
        assertEquals(false, locationIn(bytes(png + "iTXtXML:com.adobe.xmp\u0000<x:xmpmeta/>"), 36, false))
        assertEquals(null, locationIn(bytes(jpeg + "http://ns.adobe.com/xmp/extension/"), 36, false))
    }
}
