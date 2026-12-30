//! Finished pictures, shared between the thread that decodes one and the ones
//! that predict from it.
//!
//! A picture is decoded where it stays: prediction, residuals and the in-loop
//! filters all work on the samples of its frame. The rows from the published
//! count on belong to the thread that decodes it, which holds them as
//! [`Rows`]. To publish some it has to give them up first, and after that they
//! never change again, so readers need no lock: they compare a counter and
//! sleep only when the rows are not there yet. This is the one place in the
//! crate that needs `unsafe` for more than vector instructions.

#![allow(unsafe_code)]

use crate::error::Error;
use crate::simd::Sample;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Buffers of frames that are no longer needed.
///
/// A new buffer costs a page fault for every 4 or 16 KB, which adds up to a
/// noticeable part of the decoding time of a simple picture.
#[derive(Default)]
pub struct Pool(Mutex<Free>);

#[derive(Default)]
struct Free {
    samples: Vec<Box<[u16]>>,
    /// Motion of rows of coding tree blocks.
    motion: Vec<Vec<ColMotion>>,
}

impl Pool {
    /// Buffers kept: a few frames' worth. More would only hold memory.
    const LIMIT: usize = 12;

    fn free(&self) -> std::sync::MutexGuard<'_, Free> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn take(&self, len: usize) -> Box<[u16]> {
        let free = &mut self.free().samples;
        match free.iter().position(|buffer| buffer.len() == len) {
            Some(at) => free.swap_remove(at),
            None => vec![0; len].into_boxed_slice(),
        }
    }

    fn give(&self, buffer: Box<[u16]>) {
        let free = &mut self.free().samples;
        if !buffer.is_empty() {
            if free.len() == Self::LIMIT {
                free.remove(0);
            }
            free.push(buffer);
        }
    }
}

/// Samples of a frame. Those of eight bits take a byte each, which halves the
/// memory of most frames and the traffic of predicting from them.
#[derive(Clone, Copy)]
pub enum Stored<'a> {
    Bytes(&'a [u8]),
    Words(&'a [u16]),
}

/// One component. The samples are held by a raw pointer, since a reference to
/// all of them would claim the rows that another thread uses.
struct Samples {
    width: usize,
    height: usize,
    /// Two samples per element when they are bytes.
    data: *mut [u16],
    bytes: bool,
    /// Rows of luma for one of this component.
    sub_h: usize,
}

impl Samples {
    /// Rows `from..to`.
    ///
    /// # Safety
    ///
    /// Nobody may write these rows as long as the result lives.
    unsafe fn stored<'a>(&self, from: usize, to: usize) -> Stored<'a> {
        assert!(from <= to && to <= self.height);
        let (start, len) = (from * self.width, (to - from) * self.width);
        // SAFETY: in bounds by the assertion, and shared by the contract.
        unsafe {
            if self.bytes {
                let base = self.data as *const u8;
                Stored::Bytes(std::slice::from_raw_parts(base.add(start), len))
            } else {
                let base = self.data as *const u16;
                Stored::Words(std::slice::from_raw_parts(base.add(start), len))
            }
        }
    }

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
    pub fn new(
        format: Format,
        poc: i32,
        window: [usize; 4],
        log2_ctb: u32,
        pool: &Arc<Pool>,
    ) -> Frame {
        let planes = [0, 1, 2].map(|c| {
            let (width, height) = format.plane_size(c);
            let bytes = format.bit_depth == [8, 8];
            let len = if bytes {
                (width * height).div_ceil(2)
            } else {
                width * height
            };
            Samples {
                width,
                height,
                data: Box::into_raw(pool.take(len)),
                bytes,
                sub_h: if height == 0 { 1 } else { format.height.div_ceil(height) },
            }
        });
        Frame {
            format,
            poc,
            window,
            planes,
            motion: (0..format.height.div_ceil(1 << log2_ctb))
                .map(|_| OnceLock::new())
                .collect(),
            log2_ctb,
            rows: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            state: Mutex::new(None),
            changed: Condvar::new(),
            pool: Arc::clone(pool),
        }
    }

    pub fn plane(&self, c: usize) -> RefPlane<'_> {
        RefPlane {
            frame: self,
            c,
            width: self.planes[c].width,
            height: self.planes[c].height,
        }
    }

    /// Rows from `from` on of component `c`, for the thread that decodes the
    /// frame. `None` if its samples are of another type.
    ///
    /// # Safety
    ///
    /// Nobody else may use these rows as long as the result lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn rows_mut<T: Sample>(&self, c: usize, from: usize) -> Option<Strip<'_, T>> {
        let Samples { width, height, data, bytes, .. } = &self.planes[c];
        let (width, height, data, bytes) = (*width, *height, *data, *bytes);
        if bytes != (std::mem::size_of::<T>() == 1) {
            return None;
        }
        let from = from.min(height);
        // SAFETY: in bounds by the lines above, exclusive by the contract. The
        // buffer is aligned for 16 bits, and `T` is u8 or u16, which have no
        // invalid values.
        let data = unsafe {
            let first = (data as *mut T).add(from * width);
            std::slice::from_raw_parts_mut(first, (height - from) * width)
        };
        Some(Strip { data, width, height, first_row: from })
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

    /// Changes the progress under the lock, which keeps a reader from missing
    /// the wake-up between its check and its sleep.
    fn notify(&self, change: impl Fn(&Frame)) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        change(self);
        drop(state);
        self.changed.notify_all();
    }

    /// Rows of luma for one of component `c`.
    #[inline]
    fn sub_h(&self, c: usize) -> usize {
        self.planes[c].sub_h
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

    /// The samples for output, in 16 bits. The conformance window moves to the
    /// origin, so that the caller needs only its size.
    pub fn into_planes(self: Arc<Self>) -> [crate::picture::Plane; 3] {
        self.wait(DONE);
        let (sub_w, sub_h) = crate::picture::Picture::subsampling(self.format.chroma_format_idc);
        let origin = [self.window[0], self.window[1]];
        let mut unique = Arc::try_unwrap(self);
        [0, 1, 2].map(|c| {
            let (sub_w, sub_h) = if c == 0 { (1, 1) } else { (sub_w, sub_h) };
            let (left, top) = (origin[0] / sub_w, origin[1] / sub_h);
            if let Ok(frame) = &mut unique {
                let samples = &mut frame.planes[c];
                if (left, top) == (0, 0) && !samples.bytes {
                    let (width, height) = (samples.width, samples.height);
                    return crate::picture::Plane {
                        width,
                        height,
                        data: samples.take().into_vec(),
                    };
                }
            }
            let samples = match &unique {
                Ok(frame) => &frame.planes[c],
                Err(shared) => &shared.planes[c],
            };
            let (width, height) = (samples.width, samples.height);
            // SAFETY: decoding has ended, so nobody writes any more.
            let source = unsafe { samples.stored(0, height) };
            let data = match source {
                Stored::Bytes(source) => widen(source, width, left, top),
                Stored::Words(source) => widen(source, width, left, top),
            };
            crate::picture::Plane {
                width,
                height,
                data,
            }
        })
    }
}

/// A decoded picture in the buffers of the decoder, to look at its samples
/// without a copy. The decoder may still refer to it, and gets the buffers back
/// when it is dropped.
pub struct DecodedFrame(pub(crate) Arc<Frame>);

impl DecodedFrame {
    /// Size of the planes, which are those of component `c`.
    pub fn plane_size(&self, c: usize) -> (usize, usize) {
        self.0.format.plane_size(c)
    }

    /// The part to display: its origin and its size, in luma samples.
    pub fn window(&self) -> [usize; 4] {
        self.0.window
    }

    /// Bit depths of luma and chroma.
    pub fn bit_depths(&self) -> [u32; 2] {
        self.0.format.bit_depth
    }

    /// Chroma format from the SPS: 0 monochrome, 1 4:2:0, 2 4:2:2, 3 4:4:4.
    pub fn chroma_format_idc(&self) -> u32 {
        self.0.format.chroma_format_idc
    }

    /// Picture order count.
    pub fn poc(&self) -> i32 {
        self.0.poc
    }

    /// The rows of component `c`, without gaps between them. They are bytes
    /// when luma and chroma both have eight bits.
    pub fn samples(&self, c: usize) -> Stored<'_> {
        self.0.wait(DONE);
        let plane = &self.0.planes[c];
        // SAFETY: decoding has ended, so nobody writes any more. A frame of
        // which it has ended with an error is not made into one of these.
        unsafe { plane.stored(0, plane.height) }
    }
}

/// A copy of a plane in 16 bits, moved left and up. What enters at the right
/// and at the bottom is outside the picture and zero.
fn widen<T: Sample>(source: &[T], width: usize, left: usize, top: usize) -> Vec<u16> {
    // The chroma planes of a monochrome picture have no columns.
    if (left, top) == (0, 0) || width == 0 {
        return source.iter().map(|v| v.wide()).collect();
    }
    let mut data = vec![0; source.len()];
    for (to, from) in data
        .chunks_exact_mut(width)
        .zip(source.chunks_exact(width).skip(top))
    {
        for (to, from) in to.iter_mut().zip(&from[left..]) {
            *to = from.wide();
        }
    }
    data
}

impl Frame {
    /// Rows of motion that wait for reuse at most.
    const ROWS_KEPT: usize = 4 * 135;
}

impl Drop for Frame {
    fn drop(&mut self) {
        for plane in &mut self.planes {
            self.pool.give(plane.take());
        }
        let motion = &mut self.pool.free().motion;
        let rows = self.motion.iter_mut().filter_map(OnceLock::take);
        // A few frames' worth here, too.
        motion.extend(rows.take((Self::ROWS_KEPT).saturating_sub(motion.len())));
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
    pub fn rows(&self, from: usize, to: usize) -> Result<Stored<'a>, Error> {
        assert!(from <= to && to <= self.height);
        let sub_h = self.frame.sub_h(self.c);
        if !self.frame.wait((to * sub_h).min(self.frame.format.height)) {
            return Err(INCOMPLETE);
        }
        // SAFETY: rows before the published count are never written again.
        Ok(unsafe { self.frame.planes[self.c].stored(from, to) })
    }
}

/// Rows of one component that belong to a thread, from `first_row` on.
pub struct Strip<'a, T> {
    data: &'a mut [T],
    width: usize,
    height: usize,
    first_row: usize,
}

impl<'a, T: Sample> Strip<'a, T> {
    /// A whole plane.
    pub fn new(data: &'a mut [T], width: usize, height: usize) -> Self {
        assert!(data.len() == width * height);
        Strip { data, width, height, first_row: 0 }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    /// Rows of the whole plane.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Index of a sample of the plane in what [`Strip::data`] returns.
    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> usize {
        (y - self.first_row) * self.width + x
    }

    #[inline(always)]
    pub fn data(&self) -> &[T] {
        self.data
    }

    #[inline(always)]
    pub fn data_mut(&mut self) -> &mut [T] {
        self.data
    }

    /// Gives up the rows before `row`.
    fn release(&mut self, row: usize) {
        let row = row.clamp(self.first_row, self.height);
        let gone = (row - self.first_row) * self.width;
        self.data = &mut std::mem::take(&mut self.data)[gone..];
        self.first_row = row;
    }
}

/// The rows of a frame that are not published yet, or of a part of a picture
/// that is put together later.
pub struct Rows<'a, T> {
    pub planes: [Strip<'a, T>; 3],
    /// The frame and its writer's count of published rows, if they have one.
    progress: Option<(&'a Frame, &'a mut usize)>,
}

impl<'a, T: Sample> Rows<'a, T> {
    /// Rows that do not belong to a frame.
    pub fn of(planes: [Strip<'a, T>; 3]) -> Self {
        Rows { planes, progress: None }
    }

    /// Stores the motion of one coding tree block row. It has to come before
    /// the last sample rows of that coding tree block row are published.
    pub fn motion(&mut self, row: usize, motion: impl Iterator<Item = ColMotion>) {
        if let Some((frame, _)) = &self.progress {
            let mut buffer = frame.pool.free().motion.pop().unwrap_or_default();
            buffer.clear();
            buffer.extend(motion);
            let _ = frame.motion[row].set(buffer);
        }
    }

    /// Makes all luma rows before `rows`, and the chroma rows that go with
    /// them, available to readers. They cannot be changed any more.
    pub fn publish(&mut self, rows: usize) {
        let Some((frame, published)) = &mut self.progress else {
            return;
        };
        assert!(rows >= **published && rows <= frame.format.height);
        for (c, plane) in self.planes.iter_mut().enumerate() {
            plane.release(rows.div_ceil(frame.sub_h(c)));
        }
        **published = rows;
        frame.notify(|frame| frame.rows.store(rows, Ordering::Release));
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
        Writer {
            frame: Arc::clone(frame),
            published: 0,
        }
    }

    /// Whether the samples take a byte each.
    pub fn is_bytes(&self) -> bool {
        self.frame.planes[0].bytes
    }

    /// The rows that are not published, if the samples are of type `T`.
    pub fn rows<T: Sample>(&mut self) -> Option<Rows<'_, T>> {
        let frame = &*self.frame;
        let row = |c: usize| self.published.div_ceil(frame.sub_h(c));
        // SAFETY: a frame has one writer, borrowed mutably for as long as the
        // rows live. Readers only get rows before the published count, which
        // meanwhile only `Rows::publish` changes, and it gives up the rows.
        let planes = unsafe {
            [
                frame.rows_mut(0, row(0))?,
                frame.rows_mut(1, row(1))?,
                frame.rows_mut(2, row(2))?,
            ]
        };
        let progress = Some((frame, &mut self.published));
        Some(Rows { planes, progress })
    }

    /// Records an error that does not concern the samples of the frame.
    pub fn note(&self, error: Error) {
        self.frame
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert(error);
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

    fn notify(&self, change: impl Fn(&Frame)) {
        self.frame.notify(change);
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
        frame_of(1)
    }

    fn frame_of(chroma_format_idc: u32) -> Arc<Frame> {
        let format = Format {
            width: 32,
            height: 32,
            bit_depth: [8, 8],
            chroma_format_idc,
        };
        Arc::new(Frame::new(
            format,
            3,
            [2, 4, 28, 24],
            4,
            &Arc::new(Pool::default()),
        ))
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
                        let Stored::Bytes(row) = plane.rows(y, y + 1).unwrap() else {
                            panic!("8-bit samples are stored as bytes");
                        };
                        assert!(row.iter().all(|&v| v as usize == y + 100 * c));
                    }
                });
            }
            assert!(writer.rows::<u16>().is_none());
            for part in [[6, 16], [28, 32]] {
                let mut rows = writer.rows::<u8>().unwrap();
                for to in part {
                    for (c, plane) in rows.planes.iter_mut().enumerate() {
                        let (from, width) = (plane.first_row, plane.width);
                        for (i, row) in plane.data_mut().chunks_exact_mut(width).enumerate() {
                            row.fill((from + i + 100 * c) as u8);
                        }
                    }
                    rows.publish(to);
                    assert_eq!(rows.planes[1].first_row, to / 2);
                    std::thread::yield_now();
                }
            }
        });
        writer.finish(Ok(()));
        assert_eq!(frame.finish_wait(), Ok(()));
        // The window starts at (2, 4), and moves to the origin.
        let [y, u, _] = frame.into_planes();
        assert_eq!((y.data[0], u.data[0]), (4, 102));
    }

    #[test]
    fn the_window_of_a_monochrome_frame_moves_to_the_origin() {
        let frame = frame_of(0);
        let mut writer = Writer::new(&frame);
        let mut rows = writer.rows::<u8>().unwrap();
        for (i, v) in rows.planes[0].data_mut().iter_mut().enumerate() {
            *v = (i / 32 + i % 32) as u8;
        }
        rows.publish(32);
        writer.finish(Ok(()));
        let [y, u, v] = frame.into_planes();
        assert_eq!(y.data[0], 6);
        assert!(u.data.is_empty() && v.data.is_empty());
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
