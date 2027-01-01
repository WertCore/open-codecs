package org.opencodecs.ocphotos

import android.net.Uri

/**
 * Process-wide handoff of the viewer's swipe queue.  Passing every URI
 * as Intent extras exceeds the ~1 MB Binder transaction limit for
 * large libraries (TransactionTooLargeException), so the gallery
 * publishes the list here and the viewer (same process) reads it back
 * by stamp.  If the process was restarted the stamp no longer
 * matches and the viewer falls back to the single tapped URI.
 */
object PhotoQueue {
    private var items: List<PhotoItem> = emptyList()
    private var stamp: Long = 0L

    fun publish(list: List<PhotoItem>): Long {
        items = list
        stamp = System.nanoTime()
        return stamp
    }

    /** What the viewer shows, for the grid to scroll to when it comes back. */
    var lastShown: Uri? = null

    fun takeLastShown(): Uri? = lastShown.also { lastShown = null }

    fun take(stamp: Long): List<PhotoItem>? = if (stamp == this.stamp && items.isNotEmpty()) items else null
}
