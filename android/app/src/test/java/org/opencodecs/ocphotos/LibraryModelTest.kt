package org.opencodecs.ocphotos

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.Random
import java.util.TimeZone

class LibraryModelTest {
    private val zone = TimeZone.getTimeZone("Europe/Berlin")

    private fun time(text: String): Long =
        SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).apply { timeZone = zone }.parse(text)!!.time

    @Test
    fun monthsAreThoseOfTheCalendar() {
        val format = SimpleDateFormat("yyyy-MM", Locale.US).apply { timeZone = zone }
        val random = Random(1)
        val months = MonthIndex(zone)
        repeat(20_000) {
            // Steps of a few days, and some jumps, over sixty years.
            val ms = random.nextInt(1_900_000_000).toLong() * 1000
            val month = months.of(ms)
            assertEquals(format.format(ms), "%04d-%02d".format(month / 12, month % 12 + 1))
        }
        assertEquals(2025 * 12 + 2, months.of(time("2025-03-31 23:59")))
        assertEquals(2025 * 12 + 3, months.of(time("2025-04-01 00:00")))
    }

    @Test
    fun sectionsAreRuns() {
        val keys = listOf(5, 5, 4, 4, 4, 1)
        assertEquals(
            listOf(Section(5, 0, 2), Section(4, 2, 5), Section(1, 5, 6)),
            sectionsOf(keys.size) { keys[it] },
        )
        assertEquals(emptyList<Section>(), sectionsOf(0) { 0 })
    }

    private fun matches(query: String, item: SearchFacts, now: String = "2026-01-01 12:00") =
        LibrarySearch(query, Locale.US, zone, time(now)).matches(item)

    @Test
    fun searchNeedsEveryWord() {
        val item = SearchFacts("IMG_0042.HEIC", "Beach trip", "image/heic", time("2025-06-14 18:00"), false)
        for (query in listOf("", "0042", "img beach", "june", "jun 2025", "saturday heic", "photo TRIP")) {
            assertTrue(query, matches(query, item))
        }
        for (query in listOf("july", "2024", "video", "beach 2024", "favorites", "sunday", "gif")) {
            assertFalse(query, matches(query, item))
        }
        assertTrue(matches("today", item, "2025-06-14 23:30"))
        assertTrue(matches("yesterday", item, "2025-06-15 00:10"))
        assertFalse(matches("today", item, "2025-06-15 00:10"))
        val video = SearchFacts("clip.mp4", "", "video/mp4", time("2025-06-14 18:00"), true)
        assertTrue(matches("videos favorites", video))
    }

    @Test
    fun dragSelectsAndGivesBack() {
        val keys = ('a'..'h').map { it.toString() }
        val drag = DragSelection(setOf("a", "e"), keys, 2)
        assertEquals(setOf("a", "c", "d", "e", "f"), drag.at(5))
        assertEquals(setOf("a", "c", "d", "e"), drag.at(3))
        assertEquals(setOf("a", "b", "c", "e"), drag.at(-4))
        // Starting on a selected item deselects.
        val back = DragSelection(setOf("a", "b", "c", "h"), keys, 2)
        assertEquals(setOf("a", "h"), back.at(1))
    }

    @Test
    fun pagesTurnAfterADragOrAFlick() {
        fun page(drag: Float, velocity: Float, current: Int = 3) =
            pageAfterDrag(current, 5, drag, velocity, 1000f, 400f)
        assertEquals(3, page(-100f, 0f))
        assertEquals(4, page(-300f, 0f))
        assertEquals(2, page(300f, 100f))
        assertEquals(4, page(-40f, -900f))
        assertEquals(3, page(-600f, 900f))
        assertEquals(0, page(500f, 900f, 0))
        assertEquals(4, page(-500f, -900f, 4))
        assertEquals(0, pageAfterDrag(0, 0, 50f, 0f, 100f, 400f))
    }

    @Test
    fun filmstripKeepsTheCurrentItemInTheMiddle() {
        val strip = FilmstripGeometry(100, 1000, 100f)
        assertEquals(500f, strip.centerX(7, strip.offsetOf(7)), 0f)
        assertEquals(7, strip.indexAt(strip.offsetOf(7) + 40f))
        assertEquals(8, strip.indexAtX(610f, strip.offsetOf(7)))
        assertNull(strip.indexAtX(100f, 0f))
        assertEquals(0..6, strip.visible(0f))
        assertEquals(93..99, strip.visible(strip.maxOffset))
        for (index in 0 until 100) {
            val x = strip.centerX(index, 5000f)
            if (x > -50f && x < 1050f) assertTrue("$index", index in strip.visible(5000f))
        }
        assertTrue(FilmstripGeometry(0, 1000, 100f).visible(0f).isEmpty())
    }

    @Test
    fun thumbnailsFillTheirCells() {
        assertEquals(480, thumbnailEdge(360, 4032, 3024))
        assertEquals(480, thumbnailEdge(360, 3024, 4032))
        assertEquals(360, thumbnailEdge(360, 1000, 1000))
        assertEquals(720, thumbnailEdge(360, 12000, 1000))
        assertEquals(480, thumbnailEdge(360, 0, 0))
    }

    @Test
    fun daysAreRoundedUp() {
        assertEquals(30, daysLeft(30L * 86_400_000, 1000))
        assertEquals(1, daysLeft(5000, 1000))
        assertEquals(1, daysLeft(0, 1000))
    }

    @Test
    fun infoIsReadable() {
        assertEquals("Google Pixel 9", cameraLabel("Google", "Pixel 9"))
        assertEquals("Canon EOS R5", cameraLabel("Canon", "Canon EOS R5"))
        assertEquals("X", cameraLabel("X", null))
        assertNull(cameraLabel(null, null))
        assertEquals("ISO 50  ·  26 mm  ·  f/1.8  ·  1/120 s", exposureLabel(50, 26, 1.8, 0.00833))
        assertEquals("f/8  ·  2 s", exposureLabel(0, 0, 8.0, 2.0))
        assertEquals("0.5 s", exposureLabel(0, 0, 0.0, 0.5))
        assertNull(exposureLabel(0, 0, 0.0, 0.0))
    }

    @Test
    fun livePhotosAreAPhotoAndAShortMovie() {
        fun item(folder: String, name: String, ms: Long = 0) = LiveCandidate(folder, name, ms)
        val items = listOf(
            item("DCIM/", "IMG_1.HEIC"), item("DCIM/", "IMG_1.MOV", 2900),
            item("DCIM/", "img_2.mov", 1500), item("DCIM/", "IMG_2.JPG"),
            // A real video, another folder, another format, and no length.
            item("DCIM/", "IMG_3.JPG"), item("DCIM/", "IMG_3.MOV", 60_000),
            item("DCIM/", "IMG_4.JPG"), item("Movies/", "IMG_4.MOV", 2000),
            item("DCIM/", "IMG_5.JPG"), item("DCIM/", "IMG_5.MP4", 2000),
            item("DCIM/", "IMG_6.JPG"), item("DCIM/", "IMG_6.MOV"),
            // Two photos with this name.
            item("DCIM/", "IMG_7.JPG"), item("DCIM/", "IMG_7.HEIC"), item("DCIM/", "IMG_7.MOV", 2000),
            item("", "IMG_8.JPG"), item("", "IMG_8.MOV", 2000),
        )
        assertEquals(mapOf(0 to 1, 3 to 2), livePairs(items))
    }

    @Test
    fun foldersOfTheSameNameAreNotTheSame() {
        fun pairs(photoFolder: String, videoFolder: String) =
            livePairs(listOf(LiveCandidate(photoFolder, "IMG_1.HEIC", 0), LiveCandidate(videoFolder, "IMG_1.MOV", 2000)))
        fun key(volume: String?, path: String?) = folderKeyOf(34, volume, path, "1")
        val camera = key("external_primary", "DCIM/Camera/")
        assertEquals(1, pairs(camera, camera).size)
        assertEquals(0, pairs(camera, key("external_primary", "Backup/Camera/")).size)
        assertEquals(0, pairs(camera, key("0a1b-2c3d", "DCIM/Camera/")).size)
        // Before API 29 by the number of the folder; and never by nothing.
        assertEquals(1, pairs(folderKeyOf(28, null, null, "7"), folderKeyOf(28, null, null, "7")).size)
        assertEquals(0, pairs(folderKeyOf(28, null, null, "7"), folderKeyOf(28, null, null, "8")).size)
        for (unknown in listOf(key(null, "DCIM/"), key("external_primary", null), key("", ""), folderKeyOf(28, null, null, null))) {
            assertEquals("", unknown)
            assertEquals(0, pairs(unknown, unknown).size)
        }
    }

    @Test
    fun aVideoIsOnlyDeletedWhenItIsCertainlyThePhotosOwn() {
        fun removed(photoId: String?, videoId: String?) = filesToRemove("photo", "video", liveMatch(photoId, videoId))
        assertEquals(listOf("photo", "video"), removed("A-1", "A-1"))
        assertEquals(listOf("photo"), removed("A-1", "B-2"))
        // No identifier in a file, or a file that could not be read.
        assertEquals(listOf("photo"), removed(null, "A-1"))
        assertEquals(listOf("photo"), removed("A-1", null))
        assertEquals(listOf("photo"), removed(null, null))
        assertEquals(listOf("photo"), removed("", ""))
        assertEquals(listOf("photo"), filesToRemove("photo", null, LiveMatch.SAME))
    }

    @Test
    fun aStillIsNoLongerAMotionPhoto() {
        val xmp = "a GCamera:MotionPhoto=\"1\" GCamera:MotionPhotoVersion=\"1\" <Camera:MicroVideo>1</Camera:MicroVideo>"
        val bytes = xmp.toByteArray()
        noLongerMotion(bytes, bytes.size)
        assertEquals(
            "a GCamera:MotionPhoto=\"0\" GCamera:MotionPhotoVersion=\"1\" <Camera:MicroVideo>0</Camera:MicroVideo>",
            String(bytes),
        )
    }

    @Test
    fun photosHaveAboutTheSameSizeInAllWindows() {
        assertEquals(listOf(3, 2, 6), ColumnRange(411).let { listOf(it.usual, it.min, it.max) })
        // On its side, on a tablet, and in half of a split screen.
        assertEquals(7, ColumnRange(891).usual)
        assertEquals(10, ColumnRange(1280).usual)
        assertEquals(2, ColumnRange(200).usual)
        // Someone who has zoomed out to six still sees small photos after a turn.
        assertEquals(13, ColumnRange(891).forCellOf(411f / 6))
        assertEquals(6, ColumnRange(411).forCellOf(891f / 13))
    }
}
