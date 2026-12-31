//! Frames shared between decoding threads.
//!
//! A frame may still be decoded while later ones already predict from it.
//! There is one copy of its samples. The [`FrameWriter`] of the thread that
//! decodes it holds the only right to change them, and only in the lines that
//! are not final yet (reconstructed and filtered). It publishes them row by
//! row, which hands them to the readers for good: a reader waits for the lines
//! it needs and then sees the published ones only. The slices of the writer
//! and those of the readers therefore never overlap.
//!
//! The memory goes back to a [`Pool`] when the last user of a frame is gone,
//! be it the decoder or the application, so decoding settles into a fixed set
//! of buffers.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

use oc_threads::Progress;

use crate::error::{Error, Result};
use crate::inter::Source;

/// Size of a frame in macroblocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub cols: usize,
    pub rows: usize,
}

/// Lines at the end of a macroblock row that filtering the next one may still
/// change (three), or reads (one more).
pub const LAG: usize = 4;

impl Size {
    pub fn stride(self, plane: usize) -> usize {
        self.cols * mb_size(plane)
    }
    fn height(self, plane: usize) -> usize {
        self.rows * mb_size(plane)
    }
    /// Where a plane starts in the buffer. That of plane 3 is its length.
    fn start(self, plane: usize) -> usize {
        self.cols * self.rows * [0, 256, 320, 384][plane]
    }
    /// Lines that are final once `rows` macroblock rows are filtered.
    fn final_lines(self, plane: usize, rows: usize) -> usize {
        if rows >= self.rows {
            self.height(plane)
        } else {
            (rows * mb_size(plane)).saturating_sub(LAG)
        }
    }
}

/// Lines and columns of a macroblock in a plane.
pub fn mb_size(plane: usize) -> usize {
    if plane == 0 {
        16
    } else {
        8
    }
}

/// Buffers waiting to be used again.
#[derive(Default)]
pub struct Pool(Mutex<Vec<Vec<u8>>>);

impl Pool {
    fn lock(&self) -> MutexGuard<'_, Vec<Vec<u8>>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn take(&self, len: usize) -> Vec<u8> {
        let mut free = self.lock();
        // Buffers of another size are from before a change of resolution.
        free.retain(|buffer| buffer.len() == len);
        free.pop().unwrap_or_else(|| vec![0; len])
    }
}

/// A frame, complete or not.
pub struct SharedFrame {
    size: Size,
    /// The start of `buffer`.
    samples: *mut u8,
    /// Owns the memory; touched again only when the frame is dropped.
    buffer: Vec<u8>,
    pool: Arc<Pool>,
    /// Filtered macroblock rows, of which [`Size::final_lines`] are final. It
    /// ends with fewer than all of them only if a thread panicked.
    progress: Progress,
}

// SAFETY: the memory behind `samples` is written only through the one
// `FrameWriter`, in lines that are not published, and read by others only in
// published lines, whose contents `Progress` makes visible with their count.
// Everything else is immutable or synchronised.
unsafe impl Send for SharedFrame {}
unsafe impl Sync for SharedFrame {}

impl Drop for SharedFrame {
    fn drop(&mut self) {
        self.pool.lock().push(std::mem::take(&mut self.buffer));
    }
}

impl SharedFrame {
    /// A frame to decode into and the only way to write to it. What is in it
    /// is left from earlier ones.
    pub fn new(size: Size, pool: &Arc<Pool>) -> (Arc<SharedFrame>, FrameWriter) {
        let mut buffer = pool.take(size.start(3));
        let frame = Arc::new(SharedFrame {
            size,
            samples: buffer.as_mut_ptr(),
            buffer,
            pool: Arc::clone(pool),
            progress: Progress::new(),
        });
        let writer = FrameWriter {
            frame: Arc::clone(&frame),
            rows: 0,
        };
        (frame, writer)
    }

    pub fn size(&self) -> Size {
        self.size
    }

    /// The final lines of a plane.
    fn lines(&self, plane: usize) -> &[u8] {
        let lines = self.size.final_lines(plane, self.progress.rows());
        // SAFETY: these lines were final before their rows were published,
        // which was seen above, and are never written again. They lie in the
        // buffer, which lives as long as `self`.
        unsafe {
            let start = self.samples.add(self.size.start(plane));
            std::slice::from_raw_parts(start, lines * self.size.stride(plane))
        }
    }

    pub fn is_ended(&self) -> bool {
        self.progress.is_ended()
    }

    /// Waits for the end of the frame. False if it is not complete.
    pub fn wait_ended(&self) -> bool {
        self.progress.wait_ended();
        self.progress.rows() >= self.size.rows
    }

    /// A plane of a complete frame.
    pub fn plane(&self, plane: usize) -> &[u8] {
        self.lines(plane)
    }
}

/// What a thread knows of a frame that it predicts from.
pub struct Reference<'a> {
    frame: &'a SharedFrame,
    planes: [Source<'a>; 3],
    /// Final lines when `planes` was made.
    lines: [usize; 3],
}

impl<'a> Reference<'a> {
    pub fn new(frame: &'a SharedFrame) -> Reference<'a> {
        let planes = [0, 1, 2].map(|plane| Source {
            samples: frame.lines(plane),
            width: frame.size.stride(plane),
            height: frame.size.height(plane),
        });
        Reference {
            frame,
            lines: [0, 1, 2].map(|plane| planes[plane].samples.len() / planes[plane].width),
            planes,
        }
    }

    pub fn height(&self, plane: usize) -> usize {
        self.planes[plane].height
    }

    /// The plane with its first `lines` lines, for which it may have to wait.
    #[inline(always)]
    pub fn plane(&mut self, plane: usize, lines: usize) -> Result<Source<'a>> {
        if self.lines[plane] < lines {
            self.wait(plane, lines)?;
        }
        Ok(self.planes[plane])
    }

    #[cold]
    #[inline(never)]
    fn wait(&mut self, plane: usize, lines: usize) -> Result<()> {
        let rows = (lines + LAG).div_ceil(mb_size(plane));
        if !self.frame.progress.wait(rows.min(self.frame.size.rows)) {
            return Err(Error::Invalid("reference frame failed to decode"));
        }
        *self = Reference::new(self.frame);
        Ok(())
    }
}

/// The right to write a frame. There is one per frame.
pub struct FrameWriter {
    frame: Arc<SharedFrame>,
    /// Published rows, as in the frame.
    rows: usize,
}

/// The lines of one macroblock row, and the [`LAG`] lines above it unless it
/// is the first.
pub struct Row<'a> {
    pub planes: [&'a mut [u8]; 3],
    /// Lines above the row.
    pub above: usize,
}

impl FrameWriter {
    pub fn size(&self) -> Size {
        self.frame.size
    }

    /// The next row to publish.
    pub fn row(&mut self) -> Row<'_> {
        let size = self.frame.size;
        assert!(self.rows < size.rows);
        let planes = [0, 1, 2].map(|plane| {
            let first = size.final_lines(plane, self.rows);
            let end = (self.rows + 1) * mb_size(plane);
            let stride = size.stride(plane);
            // SAFETY: the lines lie in the buffer, which the frame keeps, and
            // are not published. There is one writer, which these slices
            // borrow mutably, and the planes do not overlap.
            unsafe {
                let start = self.frame.samples.add(size.start(plane) + first * stride);
                std::slice::from_raw_parts_mut(start, (end - first) * stride)
            }
        });
        Row {
            planes,
            above: if self.rows == 0 { 0 } else { LAG },
        }
    }

    /// Makes the lines of the row that are final available.
    pub fn publish(&mut self) {
        self.rows += 1;
        self.frame.progress.publish(self.rows);
    }
}

impl Drop for FrameWriter {
    fn drop(&mut self) {
        self.frame.progress.end();
    }
}

/// The segment of every macroblock (section 10), which stays as it is until a
/// frame updates all of it.
pub struct SegmentMap {
    ids: Vec<AtomicU8>,
    progress: Progress,
}

impl SegmentMap {
    /// All zero, and complete.
    pub fn zero(len: usize) -> SegmentMap {
        let map = SegmentMap::new(len);
        map.publish(Progress::ALL);
        map
    }

    /// To be filled and published in rows.
    pub fn new(len: usize) -> SegmentMap {
        SegmentMap {
            ids: (0..len).map(|_| AtomicU8::new(0)).collect(),
            progress: Progress::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn get(&self, at: usize) -> u8 {
        self.ids[at].load(Relaxed)
    }

    pub fn set(&self, at: usize, id: u8) {
        self.ids[at].store(id, Relaxed);
    }

    pub fn publish(&self, rows: usize) {
        self.progress.publish(rows);
    }

    /// Must be called when no more rows will come.
    pub fn end(&self) {
        self.progress.end();
    }

    pub fn wait(&self, rows: usize) -> Result<()> {
        if self.progress.wait(rows) {
            return Ok(());
        }
        Err(Error::Invalid("segments of a frame that failed to decode"))
    }
}
