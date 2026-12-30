//! How far a picture is decoded.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};

/// The number of rows of a picture that are final, for one thread that counts
/// it up and any number that wait for it.
///
/// Rows can be whatever the codec counts in. A reader that finds its rows
/// published makes one atomic load and may then read everything the writer
/// wrote before it published them. The writer takes a lock only if somebody
/// waits for one of the rows it has just published.
#[derive(Debug, Default)]
pub struct Progress {
    rows: AtomicUsize,
    /// Fewest rows that a sleeping thread needs, counted from the top so that
    /// the default means that none sleeps.
    missing: AtomicUsize,
    ended: AtomicBool,
    sleepers: Mutex<()>,
    changed: Condvar,
}

impl Progress {
    /// Published by a picture that is complete, and more than any number of
    /// rows.
    pub const ALL: usize = usize::MAX;

    pub fn new() -> Progress {
        Progress::default()
    }

    /// Rows published so far.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows.load(Ordering::Acquire)
    }

    /// Whether [`Progress::end`] was called.
    #[inline]
    pub fn is_ended(&self) -> bool {
        self.ended.load(Ordering::Acquire)
    }

    /// Waits until the first `rows` rows are published. False if the picture
    /// ended without them.
    #[inline]
    pub fn wait(&self, rows: usize) -> bool {
        self.rows() >= rows || self.sleep(rows)
    }

    /// Waits for the end of the picture, whichever way it ends.
    pub fn wait_ended(&self) {
        if !self.is_ended() {
            let mut guard = self.lock();
            while !self.is_ended() {
                guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    /// Makes the first `rows` rows available, which must not change any more.
    pub fn publish(&self, rows: usize) {
        debug_assert!(rows >= self.rows(), "published rows are taken back");
        self.rows.store(rows, Ordering::SeqCst);
        self.wake(rows);
    }

    /// No more rows will come. Whoever waits for others is told so.
    pub fn end(&self) {
        self.ended.store(true, Ordering::SeqCst);
        self.wake(Self::ALL);
    }

    fn lock(&self) -> MutexGuard<'_, ()> {
        self.sleepers.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cold]
    #[inline(never)]
    fn sleep(&self, rows: usize) -> bool {
        let mut guard = self.lock();
        loop {
            // The need is announced before the count is read, and the writer
            // publishes before it looks for announcements, so one of the two
            // sees the other. That takes one order for all four, hence SeqCst.
            self.missing.fetch_max(!rows, Ordering::SeqCst);
            // The count is final once the end is set, so it is read after it.
            let ended = self.ended.load(Ordering::SeqCst);
            if self.rows.load(Ordering::SeqCst) >= rows {
                return true;
            }
            if ended {
                return false;
            }
            guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Wakes the sleeping threads if `rows` are enough for one of them.
    fn wake(&self, rows: usize) {
        if !self.missing.load(Ordering::SeqCst) <= rows {
            // Held by a thread from its announcement until it sleeps.
            let _guard = self.lock();
            // Those that need more announce it again.
            self.missing.store(0, Ordering::SeqCst);
            self.changed.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn a_reader_sees_what_was_written_before_the_rows_it_waited_for() {
        const ROWS: usize = 40;
        for round in 1..200u32 {
            let progress = Progress::new();
            let data: Vec<AtomicU32> = (0..ROWS).map(|_| AtomicU32::new(0)).collect();
            std::thread::scope(|scope| {
                for first in 0..4 {
                    let (progress, data) = (&progress, &data);
                    scope.spawn(move || {
                        for row in (first..ROWS).step_by(first + 1) {
                            assert!(progress.wait(row + 1));
                            assert_eq!(data[row].load(Ordering::Relaxed), round);
                        }
                        assert!(progress.wait(Progress::ALL));
                    });
                }
                for (row, value) in data.iter().enumerate() {
                    value.store(round, Ordering::Relaxed);
                    progress.publish(row + 1);
                }
                progress.publish(Progress::ALL);
                progress.end();
            });
        }
    }

    #[test]
    fn the_end_releases_everyone_but_keeps_the_rows() {
        let progress = Progress::new();
        progress.publish(3);
        std::thread::scope(|scope| {
            let more = scope.spawn(|| progress.wait(4));
            let all = scope.spawn(|| progress.wait(Progress::ALL));
            let end = scope.spawn(|| progress.wait_ended());
            assert!(!progress.is_ended());
            progress.end();
            assert!(!more.join().unwrap() && !all.join().unwrap());
            end.join().unwrap();
        });
        assert!(progress.wait(3) && !progress.wait(4) && progress.is_ended());
        progress.wait_ended();
    }
}
