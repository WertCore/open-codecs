//! Threads that wait for each other, row by row.

use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex};

/// How far the rows of a picture are.
pub struct Progress {
    /// Finished coding tree blocks of each row.
    done: Vec<AtomicUsize>,
    /// Threads that sleep until another row is further.
    sleeping: AtomicUsize,
    sleep: Mutex<()>,
    wake: Condvar,
}

impl Progress {
    pub fn new(rows: usize) -> Progress {
        Progress {
            done: (0..rows).map(|_| AtomicUsize::new(0)).collect(),
            sleeping: AtomicUsize::new(0),
            sleep: Mutex::new(()),
            wake: Condvar::new(),
        }
    }

    pub fn restart(&self) {
        for done in &self.done {
            done.store(0, Relaxed);
        }
    }

    /// Returns when `done` blocks of a row are finished.
    pub fn wait_for(&self, row: usize, done: usize) {
        let ready = |order| self.done[row].load(order) >= done;
        for _ in 0..200 {
            if ready(Acquire) {
                return;
            }
            std::hint::spin_loop();
        }
        // Both sides write, then read: either this sees the progress, or
        // `advance` sees that somebody sleeps.
        self.sleeping.fetch_add(1, SeqCst);
        let mut guard = self.sleep.lock().unwrap();
        while !ready(SeqCst) {
            guard = self.wake.wait(guard).unwrap();
        }
        drop(guard);
        self.sleeping.fetch_sub(1, SeqCst);
    }

    pub fn advance(&self, row: usize, done: usize) {
        self.done[row].store(done, SeqCst);
        if self.sleeping.load(SeqCst) > 0 {
            drop(self.sleep.lock().unwrap());
            self.wake.notify_all();
        }
    }

    /// Lets threads go on that wait for one that panicked, which ends them all.
    pub fn release(&self) {
        for row in 0..self.done.len() {
            self.advance(row, usize::MAX);
        }
    }
}

/// Lets the others go on when the thread that has this panics.
pub struct Release<'a>(pub &'a Progress);

impl Drop for Release<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.release();
        }
    }
}
