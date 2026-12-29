//! Finished pictures, shared between the thread that decodes one and the ones
//! that predict from it.
//!
//! A frame receives its samples row by row, after all in-loop filters. The
//! rows below the published count belong to the writer alone, the ones above
//! never change again, so readers need no lock: they compare a counter and
//! sleep only when the rows are not there yet. This is the one place in the
//! crate that needs `unsafe` for more than vector instructions.

#![allow(unsafe_code)]

use crate::error::Error;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Sample buffers of frames that are no longer needed.
///
/// A new buffer costs a page fault for every 4 or 16 KB, which adds up to a
/// noticeable part of the decoding time of a simple picture.
#[derive(Default)]
pub struct Pool(Mutex<Vec<Box<[u16]>>>);

impl Pool {
    /// Buffers kept: a few frames' worth. More would only hold memory.
    const LIMIT: usize = 12;

    fn take(&self, len: usize) -> Box<[u16]> {
        let mut free = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match free.iter().position(|buffer| buffer.len() == len) {
            Some(at) => free.swap_remove(at),
            None => vec![0; len].into_boxed_slice(),
        }
    }

    fn give(&self, buffer: Box<[u16]>) {
        let mut free = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if !buffer.is_empty() {
            if free.len() == Self::LIMIT {
                free.remove(0);
            }
            free.push(buffer);
        }
    }
}

/// One component. The samples are held by a raw pointer, since a reference to
/// all of them would claim the rows that another thread uses.
struct Samples {
    width: usize,
    height: usize,
    data: *mut [u16],
}

impl Samples {
    /// Takes the buffer out and leaves an empty one.
    fn take(&mut self) -> Box<[u16]> {
        let empty = Box::into_raw(Box::<[u16]>::default());
        // SAFETY: `data` always comes from `Box::into_raw`, here or in
        // `Frame::new`, and `&mut self` rules out slices borrowed from it.
        unsafe { Box::from_raw(std::mem::replace(&mut self.data, empty)) }
    }
}

impl Drop for Samples {
    fn drop(&mut self) {
        // SAFETY: as in `take`; nothing uses the pointer afterwards.
        drop(unsafe { Box::from_raw(self.data) });
    }
}

/// Motion of one 16x16 block, which is all that temporal prediction reads
/// (8.5.3.2.8). References are kept as order counts, since the indices only
/// have a meaning within their slice.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct ColMotion {
    pub mv: [[i16; 2]; 2],
    pub poc: [i32; 2],
    /// Bit `l`: list `l` is used. Bit `2 + l`: its picture is long term.
    pub flags: u8,
}

/// Size and format of a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Format {
    pub width: usize,
    pub height: usize,
    pub bit_depth: [u32; 2],
    pub chroma_format_idc: u32,
}

impl Format {
    /// Width and height of component `c`, zero when it does not exist.
    pub fn plane_size(&self, c: usize) -> (usize, usize) {
        let (sub_w, sub_h) = crate::picture::Picture::subsampling(self.chroma_format_idc);
        if c == 0 {
            (self.width, self.height)
        } else if self.chroma_format_idc == 0 {
            (0, 0)
        } else {
            (self.width.div_ceil(sub_w), self.height.div_ceil(sub_h))
        }
    }
}

pub struct Frame {
    pub format: Format,
    pub poc: i32,
    /// Conformance window: origin and size in luma samples.
    pub window: [usize; 4],
    planes: [Samples; 3],
    /// Motion by coding tree block row, in rows of 16x16 blocks.
    motion: Vec<OnceLock<Vec<ColMotion>>>,
    log2_ctb: u32,
    /// Luma rows that are final. `DONE` once the frame is complete.
    rows: AtomicUsize,
    /// Set when decoding stopped early: no further rows will come.
    failed: AtomicBool,
    state: Mutex<Option<Error>>,
    changed: Condvar,
    pool: Arc<Pool>,
}

const DONE: usize = usize::MAX;

/// What predicting from rows that were never decoded ends in.
const INCOMPLETE: Error = Error::Decode("reference picture is incomplete");

// SAFETY: the pointers in `planes` are all that keeps a frame from being Send
// and Sync. They own their memory, like the boxes they come from. The writer
// touches rows at or past `rows`, readers only get rows before it, and the
// counter is stored with Release and loaded with Acquire ordering, so whoever
// sees the count sees the samples.
unsafe impl Send for Frame {}
unsafe impl Sync for Frame {}

impl Frame {
    pub fn new(format: Format, poc: i32, window: [usize; 4], log2_ctb: u32, pool: &Arc<Pool>) -> Frame {
        let planes = [0, 1, 2].map(|c| {
            let (width, height) = format.plane_size(c);
            Samples { width, height, data: Box::into_raw(pool.take(width * height)) }
        });
        Frame {
            format,
            poc,
            window,
            planes,
            motion: (0..format.height.div_ceil(1 << log2_ctb)).map(|_| OnceLock::new()).collect(),
            log2_ctb,
            rows: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            state: Mutex::new(None),
            changed: Condvar::new(),
            pool: Arc::clone(pool),
        }
    }

    pub fn plane(&self, c: usize) -> RefPlane<'_> {
        RefPlane { frame: self, c, width: self.planes[c].width, height: self.planes[c].height }
    }

    /// Rows `from..to` of component `c` for the decoding thread to fill.
    ///
    /// # Safety
    ///
    /// Only the thread that decodes the frame may call this, only for rows it
    /// has not published, and the slice must be gone before the next call for
    /// the same rows and before they are published.
    #[allow(clippy::mut_from_ref)]
    unsafe fn rows_mut(&self, c: usize, from: usize, to: usize) -> &mut [u16] {
        let plane = &self.planes[c];
        let (from, to) = (from.min(plane.height), to.min(plane.height));
        assert!(from <= to);
        // SAFETY: in bounds by the lines above, exclusive by the contract.
        unsafe {
            let base = plane.data as *mut u16;
            std::slice::from_raw_parts_mut(base.add(from * plane.width), (to - from) * plane.width)
        }
    }

    /// Waits until the first `rows` luma rows are final. False if they never
    /// will be.
    #[inline]
    fn wait(&self, rows: usize) -> bool {
        self.rows.load(Ordering::Acquire) >= rows || self.wait_slow(rows)
    }

    #[cold]
    fn wait_slow(&self, rows: usize) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if self.rows.load(Ordering::Acquire) >= rows {
                return true;
            }
            if self.failed.load(Ordering::Acquire) {
                return false;
            }
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Motion of the 16x16 block that covers the luma sample `(x, y)`, or
    /// `None` where there is none to predict from.
    pub fn motion_at(&self, x: usize, y: usize) -> Result<Option<ColMotion>, Error> {
        let row = y >> self.log2_ctb;
        let motion = match self.motion[row].get() {
            Some(motion) => motion,
            None => {
                // The motion of a row is stored before its last sample rows.
                self.wait(((row + 1) << self.log2_ctb).min(self.format.height));
                self.motion[row].get().ok_or(INCOMPLETE)?
            }
        };
        let line = (y & ((1 << self.log2_ctb) - 1)) >> 4;
        let motion = motion[line * self.format.width.div_ceil(16) + (x >> 4)];
        Ok((motion.flags & 3 != 0).then_some(motion))
    }

    /// Whether decoding has ended, one way or the other.
    pub fn is_finished(&self) -> bool {
        self.rows.load(Ordering::Acquire) == DONE || self.failed.load(Ordering::Acquire)
    }

    /// Waits for the end of decoding and returns the error it ended with.
    pub fn finish_wait(&self) -> Result<(), Error> {
        if self.wait(DONE) {
            return Ok(());
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Err(state.clone().unwrap_or(INCOMPLETE))
    }

    /// The error noted on a frame that is complete all the same.
    pub fn take_note(&self) -> Option<Error> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// The samples inside the conformance window, for output.
    pub fn into_planes(self: Arc<Self>) -> [crate::picture::Plane; 3] {
        self.wait(DONE);
        let (sub_w, sub_h) = crate::picture::Picture::subsampling(self.format.chroma_format_idc);
        let shared = match Arc::try_unwrap(self) {
            Ok(mut frame) if frame.window[..2] == [0, 0] => {
                return [0, 1, 2].map(|c| {
                    let plane = &mut frame.planes[c];
                    crate::picture::Plane {
                        width: plane.width,
                        height: plane.height,
                        data: plane.take().into_vec(),
                    }
                });
            }
            Ok(frame) => Arc::new(frame),
            Err(shared) => shared,
        };
        // The window moves to the origin, so the caller needs only its size.
        [0, 1, 2].map(|c| {
            let plane = shared.plane(c);
            let (left, top) = match c {
                0 => (shared.window[0], shared.window[1]),
                _ => (shared.window[0] / sub_w, shared.window[1] / sub_h),
            };
            let (width, height) = (plane.width, plane.height);
            // SAFETY: decoding has ended, so nobody writes any more.
            let source: &[u16] = unsafe { &*shared.planes[c].data };
            let data = if (left, top) == (0, 0) {
                source.to_vec()
            } else {
                let mut data = vec![0; width * height];
                let rows = source.chunks_exact(width.max(1)).skip(top);
                for (to, from) in data.chunks_exact_mut(width.max(1)).zip(rows) {
                    to[..width - left].copy_from_slice(&from[left..]);
                }
                data
            };
            crate::picture::Plane { width, height, data }
        })
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        for plane in &mut self.planes {
            self.pool.give(plane.take());
        }
    }
}

/// One component of a reference frame.
#[derive(Clone, Copy)]
pub struct RefPlane<'a> {
    frame: &'a Frame,
    c: usize,
    pub width: usize,
    pub height: usize,
}

impl<'a> RefPlane<'a> {
    /// Rows `from..to`, as soon as they are final.
    #[inline]
    pub fn rows(&self, from: usize, to: usize) -> Result<&'a [u16], Error> {
        assert!(from <= to && to <= self.height);
        let sub_h = if self.c == 0 { 1 } else { self.frame.format.height.div_ceil(self.height) };
        if !self.frame.wait((to * sub_h).min(self.frame.format.height)) {
            return Err(INCOMPLETE);
        }
        // SAFETY: in bounds by the assertion, and final by the wait: rows
        // before the published count are never written again.
        unsafe {
            let base = self.frame.planes[self.c].data as *const u16;
            Ok(std::slice::from_raw_parts(base.add(from * self.width), (to - from) * self.width))
        }
    }
}

/// The right to write a frame. There is one per frame, and dropping it ends
/// the frame, so that nobody waits for a thread that has given up.
pub struct Writer {
    frame: Arc<Frame>,
    published: usize,
}

impl Writer {
    pub fn new(frame: &Arc<Frame>) -> Writer {
        Writer { frame: Arc::clone(frame), published: 0 }
    }

    /// The rows of component `c` from the first unpublished one up to those
    /// that belong to the luma row `to`, with the index of the first.
    pub fn rows(&mut self, c: usize, to: usize) -> (usize, &mut [u16]) {
        let height = self.frame.planes[c].height;
        let sub_h = if c == 0 || height == 0 { 1 } else { self.frame.format.height.div_ceil(height) };
        let from = self.published / sub_h;
        assert!(to >= self.published);
        // SAFETY: a frame has one writer, borrowed mutably for as long as the
        // slice lives, and `published` has not passed these rows.
        (from, unsafe { self.frame.rows_mut(c, from, to.div_ceil(sub_h)) })
    }

    /// Stores the motion of one coding tree block row. It has to come before
    /// the last sample rows of that coding tree block row are published.
    pub fn motion(&mut self, row: usize, motion: Vec<ColMotion>) {
        let _ = self.frame.motion[row].set(motion);
    }

    /// Makes all luma rows before `rows`, and the chroma rows that go with
    /// them, available to readers.
    pub fn publish(&mut self, rows: usize) {
        assert!(rows >= self.published && rows <= self.frame.format.height);
        self.published = rows;
        self.notify(|frame| frame.rows.store(rows, Ordering::Release));
    }

    /// Records an error that does not concern the samples of the frame.
    pub fn note(&self, error: Error) {
        self.frame.state.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(error);
    }

    /// Ends the frame, with the reason if it is not complete.
    pub fn finish(mut self, result: Result<(), Error>) {
        self.end(result);
    }

    fn end(&mut self, result: Result<(), Error>) {
        self.published = DONE;
        match result {
            Ok(()) => self.notify(|frame| frame.rows.store(DONE, Ordering::Release)),
            Err(error) => {
                *self.frame.state.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                self.notify(|frame| frame.failed.store(true, Ordering::Release));
            }
        }
    }

    /// Changes the progress under the lock, which keeps a reader from missing
    /// the wake-up between its check and its sleep.
    fn notify(&self, change: impl Fn(&Frame)) {
        let state = self.frame.state.lock().unwrap_or_else(|e| e.into_inner());
        change(&self.frame);
        drop(state);
        self.frame.changed.notify_all();
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if self.published != DONE {
            self.end(Err(Error::Decode("picture was not completed")));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> Arc<Frame> {
        let format = Format { width: 32, height: 32, bit_depth: [8, 8], chroma_format_idc: 1 };
        Arc::new(Frame::new(format, 3, [2, 4, 28, 24], 4, &Arc::new(Pool::default())))
    }

    #[test]
    fn readers_see_every_row_the_writer_published() {
        let frame = frame();
        let mut writer = Writer::new(&frame);
        std::thread::scope(|scope| {
            for c in 0..3 {
                let plane = frame.plane(c);
                scope.spawn(move || {
                    for y in 0..plane.height {
                        assert!(plane.rows(y, y + 1).unwrap().iter().all(|&v| v == (y + 100 * c) as u16));
                    }
                });
            }
            for to in [6, 16, 28, 32] {
                for c in 0..3 {
                    let width = frame.plane(c).width;
                    let (from, rows) = writer.rows(c, to);
                    for (i, row) in rows.chunks_exact_mut(width).enumerate() {
                        row.fill((from + i + 100 * c) as u16);
                    }
                }
                writer.publish(to);
                std::thread::yield_now();
            }
        });
        writer.finish(Ok(()));
        assert_eq!(frame.finish_wait(), Ok(()));
        // The window starts at (2, 4), and moves to the origin.
        let [y, u, _] = frame.into_planes();
        assert_eq!((y.data[0], u.data[0]), (4, 102));
    }

    #[test]
    fn an_abandoned_frame_ends_with_an_error() {
        let frame = frame();
        let reader = Arc::clone(&frame);
        let waiting = std::thread::spawn(move || reader.finish_wait());
        drop(Writer::new(&frame));
        assert!(waiting.join().unwrap().is_err());
        assert!(frame.motion_at(0, 0).is_err());
        assert!(frame.plane(0).rows(0, 1).is_err());
    }
}
