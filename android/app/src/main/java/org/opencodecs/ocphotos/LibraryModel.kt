package org.opencodecs.ocphotos

import java.util.Calendar
import java.util.GregorianCalendar
import java.util.Locale
import java.util.TimeZone
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/*
 * The parts of the library and the viewer that need no Android classes, so that
 * they can be tested on any machine.
 */

/**
 * The calendar month of a time as `year * 12 + month`.  Times that come in order,
 * as in the library, need one calendar computation per month and not one each.
 */
class MonthIndex(zone: TimeZone = TimeZone.getDefault()) {
    private val calendar = GregorianCalendar(zone)
    private var start = 0L
    private var end = 0L
    private var month = 0

    fun of(timeMs: Long): Int {
        if (timeMs in start until end) return month
        calendar.timeInMillis = timeMs
        month = calendar.get(Calendar.YEAR) * 12 + calendar.get(Calendar.MONTH)
        calendar.set(calendar.get(Calendar.YEAR), calendar.get(Calendar.MONTH), 1, 0, 0, 0)
        calendar.set(Calendar.MILLISECOND, 0)
        start = calendar.timeInMillis
        calendar.add(Calendar.MONTH, 1)
        end = calendar.timeInMillis
        return month
    }
}

/** Items `[from, to)` of a list that share a month (or year). */
data class Section(val key: Int, val from: Int, val to: Int) {
    val size: Int get() = to - from
}

/** Splits a list into runs with the same [keyOf]. */
fun sectionsOf(count: Int, keyOf: (Int) -> Int): List<Section> {
    val sections = ArrayList<Section>()
    var from = 0
    while (from < count) {
        val key = keyOf(from)
        var to = from + 1
        while (to < count && keyOf(to) == key) to++
        sections.add(Section(key, from, to))
        from = to
    }
    return sections
}

/** What the search looks at. */
class SearchFacts(
    val name: String,
    val folder: String,
    val mime: String,
    val timeMs: Long,
    val favorite: Boolean,
)

/**
 * A search like "beach june 2025 video": every word must fit the name, the
 * folder, the date or the kind of an item.
 */
class LibrarySearch(
    text: String,
    private val locale: Locale = Locale.getDefault(),
    zone: TimeZone = TimeZone.getDefault(),
    nowMs: Long = System.currentTimeMillis(),
) {
    private val words = text.lowercase(locale).split(Regex("[\\s,]+")).filter { it.isNotEmpty() }
    private val calendar = GregorianCalendar(zone, locale)
    private val today: Int
    private val monthNames: List<String>
    private val dayNames: List<String>

    init {
        calendar.timeInMillis = nowMs
        today = dayNumber()
        val symbols = java.text.DateFormatSymbols.getInstance(locale)
        monthNames = symbols.months.map { it.lowercase(locale) }
        dayNames = symbols.weekdays.map { it.lowercase(locale) }
    }

    val isEmpty: Boolean get() = words.isEmpty()

    private fun dayNumber(): Int {
        val offset = calendar.get(Calendar.ZONE_OFFSET) + calendar.get(Calendar.DST_OFFSET)
        return Math.floorDiv(calendar.timeInMillis + offset, 86_400_000L).toInt()
    }

    fun matches(item: SearchFacts): Boolean {
        val name = item.name.lowercase(locale)
        val folder = item.folder.lowercase(locale)
        var dated = false
        return words.all { word ->
            if (name.contains(word) || folder.contains(word) || matchesKind(word, item)) return@all true
            if (!dated) {
                calendar.timeInMillis = item.timeMs
                dated = true
            }
            matchesDate(word)
        }
    }

    private fun matchesKind(word: String, item: SearchFacts): Boolean {
        val mime = item.mime.lowercase(Locale.US)
        return when (word) {
            "video", "videos" -> mime.startsWith("video/")
            "photo", "photos", "picture", "pictures" -> mime.startsWith("image/") && mime != "image/gif"
            "gif", "gifs" -> mime == "image/gif"
            "heic", "heif" -> mime == "image/heic" || mime == "image/heif"
            "jpg", "jpeg" -> mime == "image/jpeg"
            "png", "webp", "avif" -> mime == "image/$word"
            "favorite", "favorites", "favourite", "favourites" -> item.favorite
            else -> false
        }
    }

    private fun matchesDate(word: String): Boolean {
        val day = dayNumber()
        return when {
            word == "today" -> day == today
            word == "yesterday" -> day == today - 1
            word.length == 4 && word.all { it.isDigit() } ->
                calendar.get(Calendar.YEAR) == word.toInt()
            word.length < 3 -> false
            else -> monthNames.getOrElse(calendar.get(Calendar.MONTH)) { "" }.startsWith(word) ||
                dayNames.getOrElse(calendar.get(Calendar.DAY_OF_WEEK)) { "" }.startsWith(word)
        }
    }
}

/**
 * Selecting by dragging over the grid.  The first item decides whether the drag
 * selects or deselects; going back undoes what the drag did beyond the finger.
 */
class DragSelection(private val before: Set<String>, private val keys: List<String>, private val anchor: Int) {
    private val selecting = keys[anchor] !in before

    fun at(position: Int): LinkedHashSet<String> {
        val result = LinkedHashSet(before)
        val current = position.coerceIn(0, keys.lastIndex)
        for (index in min(anchor, current)..max(anchor, current)) {
            if (selecting) result.add(keys[index]) else result.remove(keys[index])
        }
        return result
    }
}

/**
 * The page to go to when the finger lifts: the next one after a drag of more
 * than [threshold] of the width, or a flick, unless it goes back at the end.
 */
fun pageAfterDrag(
    current: Int,
    count: Int,
    dragPx: Float,
    velocityPx: Float,
    widthPx: Float,
    minFlingPx: Float,
    threshold: Float = 0.22f,
): Int {
    val direction = when {
        abs(velocityPx) >= minFlingPx && dragPx != 0f ->
            // A flick against the drag stays on the page.
            if ((velocityPx > 0) == (dragPx > 0)) (if (dragPx > 0) -1 else 1) else 0
        dragPx > widthPx * threshold -> -1
        dragPx < -widthPx * threshold -> 1
        else -> 0
    }
    return (current + direction).coerceIn(0, max(0, count - 1))
}

/** Positions in the viewer's filmstrip, whose current item is in the middle. */
class FilmstripGeometry(val count: Int, val widthPx: Int, val stepPx: Float) {
    /** Scroll offset at which [index] is in the middle. */
    fun offsetOf(index: Int): Float = index * stepPx

    val maxOffset: Float get() = max(0, count - 1) * stepPx

    fun indexAt(offset: Float): Int =
        if (count == 0) 0 else (offset / stepPx).roundToInt().coerceIn(0, count - 1)

    /** The item under a touch at [x], or null beside the strip. */
    fun indexAtX(x: Float, offset: Float): Int? {
        val index = ((x - widthPx / 2f + offset) / stepPx).roundToInt()
        return index.takeIf { it in 0 until count }
    }

    fun visible(offset: Float): IntRange {
        if (count == 0) return IntRange.EMPTY
        val half = (widthPx / 2f / stepPx).toInt() + 1
        val center = indexAt(offset)
        return max(0, center - half)..min(count - 1, center + half)
    }

    fun centerX(index: Int, offset: Float): Float = widthPx / 2f + offsetOf(index) - offset
}

/**
 * Longest edge to decode for a square cell of [cellPx] that is filled by the
 * middle of the picture, so that its shorter edge is as large as the cell.
 */
fun thumbnailEdge(cellPx: Int, width: Int, height: Int): Int {
    if (width <= 0 || height <= 0) return cellPx * 4 / 3
    val longest = max(width, height).toLong()
    val shortest = min(width, height).toLong()
    // Panoramas get no more than twice the cell.
    return (cellPx * longest / shortest).coerceAtMost(cellPx * 2L).toInt()
}

/** Whole days until [expiresMs], at least one, for "29 days left". */
fun daysLeft(expiresMs: Long, nowMs: Long): Int {
    val day = 86_400_000L
    return max(1L, (expiresMs - nowMs + day - 1) / day).toInt()
}

/** "Google Pixel 9", without saying the maker twice; null when unknown. */
fun cameraLabel(make: String?, model: String?): String? = when {
    model == null -> make
    make == null || model.startsWith(make, ignoreCase = true) -> model
    else -> "$make $model"
}

/** "ISO 50  ·  26 mm  ·  f/1.8  ·  1/120 s" from what is known, or null. */
fun exposureLabel(iso: Int, focalMm: Int, aperture: Double, seconds: Double): String? {
    val parts = ArrayList<String>()
    if (iso > 0) parts.add("ISO $iso")
    if (focalMm > 0) parts.add("$focalMm mm")
    if (aperture > 0) parts.add("f/" + String.format(Locale.US, "%.1f", aperture).removeSuffix(".0"))
    if (seconds >= 0.3) {
        parts.add(String.format(Locale.US, "%.1f", seconds).removeSuffix(".0") + " s")
    } else if (seconds > 0) {
        parts.add("1/${(1 / seconds).roundToInt()} s")
    }
    return parts.takeIf { it.isNotEmpty() }?.joinToString("  ·  ")
}

/** What the share sheet says about places. */
enum class LocationNotice { INCLUDED, POSSIBLE, NONE }

/**
 * The notice for files of which each has a location, has none, or is unknown
 * (null).  Only when all are known to have none is there nothing to say.
 */
fun noticeOf(locations: List<Boolean?>): LocationNotice = when {
    locations.any { it == true } -> LocationNotice.INCLUDED
    locations.any { it == null } -> LocationNotice.POSSIBLE
    else -> LocationNotice.NONE
}

/**
 * Whether the photo [file] has a location, given what Android found in its EXIF
 * data ([exifHasOne], null when reading failed).  Null means that nobody can tell:
 * Android does not say when it cannot read the EXIF data of a format, so "none"
 * only counts for those that version [api] is known to read.  XMP can have a
 * location as well.
 */
fun locationIn(file: ByteArray, api: Int, exifHasOne: Boolean?): Boolean? {
    if (exifHasOne == true || contains(file, "GPSLatitude")) return true
    if (exifHasOne == null) return null
    val box = if (file.size >= 12) String(file, 4, 8, Charsets.ISO_8859_1) else ""
    val readable = when {
        contains(file, "\u00ff\u00d8\u00ff", limit = 0) -> true
        contains(file, "\u0089PNG", limit = 0) -> api >= 30
        contains(file, "RIFF", limit = 0) -> api >= 30
        box.startsWith("ftypavi") || contains(file, "avif", limit = 64) -> api >= 31
        box.startsWith("ftyp") -> api >= 28
        else -> false
    }
    // XMP that is compressed (PNG) or in several parts (JPEG) was not searched.
    val hidden = contains(file, "xmp/extension/") ||
        (contains(file, "XML:com.adobe.xmp") && !contains(file, "xmpmeta"))
    return if (readable && !hidden) false else null
}

/** Whether [text] starts at one of the first [limit] + 1 bytes of [data]. */
private fun contains(data: ByteArray, text: String, limit: Int = Int.MAX_VALUE): Boolean {
    val last = min(data.size - text.length, limit)
    val first = text[0].code.toByte()
    for (at in 0..last) {
        if (data[at] == first && text.indices.all { data[at + it] == text[it].code.toByte() }) return true
    }
    return false
}

/** Whether a photo and a video are the two files of one Live Photo. */
enum class LiveMatch { SAME, DIFFERENT, UNKNOWN }

/** By the identifiers in the files, which are null when they could not be read. */
fun liveMatch(photoId: String?, videoId: String?): LiveMatch = when {
    photoId.isNullOrBlank() || videoId.isNullOrBlank() -> LiveMatch.UNKNOWN
    photoId == videoId -> LiveMatch.SAME
    else -> LiveMatch.DIFFERENT
}

/** The files that go when a photo is deleted: the video only if it is certain. */
fun <T : Any> filesToRemove(photo: T, video: T?, match: LiveMatch): List<T> =
    if (video != null && match == LiveMatch.SAME) listOf(photo, video) else listOf(photo)

/**
 * Identifies the folder of a file in the media library, or "" when that cannot be
 * told.  The name of a folder is not enough: there can be several of the same.
 */
fun folderKeyOf(api: Int, volume: String?, path: String?, bucketId: String?): String = when {
    api >= 29 -> if (volume.isNullOrBlank() || path.isNullOrBlank()) "" else "$volume:$path"
    bucketId.isNullOrBlank() -> ""
    else -> "bucket:$bucketId"
}

/** What says whether a photo and a video are the two files of a Live Photo. */
class LiveCandidate(val folder: String, val name: String, val durationMs: Long)

/**
 * The photos and videos, by their index, that are Live Photos: a HEIC or JPEG and
 * a QuickTime video of a few seconds with the same name in the same folder, as
 * they come from an iPhone.  Names that are not unique are left alone.
 */
fun livePairs(items: List<LiveCandidate>): Map<Int, Int> {
    val videos = HashMap<String, Int>()
    val photos = HashMap<String, Int>()
    val ambiguous = HashSet<String>()
    for ((index, item) in items.withIndex()) {
        val video = when (item.name.substringAfterLast('.', "").lowercase(Locale.US)) {
            "mov" -> true
            "heic", "jpg", "jpeg" -> false
            else -> continue
        }
        if (item.folder.isEmpty() || (video && item.durationMs !in 1..LIVE_MAX_MS)) continue
        val key = "${item.folder}/${item.name.substringBeforeLast('.')}".lowercase(Locale.US)
        if ((if (video) videos else photos).put(key, index) != null) ambiguous.add(key)
    }
    val pairs = HashMap<Int, Int>()
    for ((key, video) in videos) if (key !in ambiguous) photos[key]?.let { pairs[it] = video }
    return pairs
}

private const val LIVE_MAX_MS = 6500L

/** Turns off what says that a photo has a video, in the XMP packet at its start. */
fun noLongerMotion(file: ByteArray, size: Int) {
    for (name in listOf("MotionPhoto", "MicroVideo")) {
        for (text in listOf("$name=\"1\"", "$name>1<", "$name='1'")) {
            val pattern = text.toByteArray()
            var at = 0
            while (at + pattern.size <= size) {
                if (pattern.indices.all { file[at + it] == pattern[it] }) file[at + text.indexOf('1')] = '0'.code.toByte()
                at++
            }
        }
    }
}

/** How many photos next to each other suit a window of [widthDp]. */
class ColumnRange(private val widthDp: Int) {
    val min: Int get() = (widthDp / 220).coerceAtLeast(2)
    val max: Int get() = (widthDp / 62).coerceIn(min, 24)

    /** Three on a phone, and photos of about the same size elsewhere. */
    val usual: Int get() = forCellOf(130f)

    /** Cards with an album each. */
    val albums: Int get() = min

    fun forCellOf(dp: Float): Int = (widthDp / dp.coerceAtLeast(1f)).roundToInt().coerceIn(min, max)
}
