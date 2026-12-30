//! Pictures shared between the thread that decodes one and those that predict
//! from it.
//!
//! A picture is reconstructed and filtered in place. Rows below the published
//! count belong to the writer alone, those above never change again, so
//! readers need no lock: they compare a counter, and sleep only if the rows
//! are not there yet. What later pictures need to be parsed is published
//! once, as soon as the picture itself is parsed.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use oc_threads::Progress;

use crate::cdfs::Cdfs;
use crate::error::{Error, Result};
use crate::frame::{FilmGrainParams, FrameHeader};
use crate::frame_data::Motion;
use crate::grain;
use crate::grid::Grid;
use crate::sequence::ColorConfig;
use crate::simd::Pixel;

/// Sample buffers of pictures that are no longer needed. A new buffer costs a
/// page fault for every 4 or 16 KB.
#[derive(Default)]
pub struct Pool {
    free: Mutex<Vec<Box<[u16]>>>,
    /// Pictures with film grain that wait to be shown.
    grained: AtomicUsize,
}

impl Pool {
    /// Buffers kept: those of a few pictures.
    const LIMIT: usize = 12;
    /// Pictures that get their film grain in advance.
    const GRAINED: usize = 3;

    fn take(&self, len: usize) -> Box<[u16]> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        match free.iter().position(|buffer| buffer.len() == len) {
            Some(at) => free.swap_remove(at),
            None => {
                // Another size is not coming back soon.
                free.retain(|buffer| buffer.len() * 5 > len || buffer.len() == len / 4);
                vec![0; len].into_boxed_slice()
            }
        }
    }

    fn give(&self, buffer: Box<[u16]>) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if !buffer.is_empty() {
            if free.len() == Self::LIMIT {
                free.remove(0);
            }
            free.push(buffer);
        }
    }
}

/// One plane. The samples are held by a raw pointer, since a reference to all
/// of them would claim the rows that another thread uses.
struct Samples {
    /// Size of the picture in this plane.
    width: usize,
    height: usize,
    /// Rows are longer and more than that, to end with whole blocks.
    stride: usize,
    rows: usize,
    /// Set by [`Writer::allocate`]. It comes from `Box::into_raw`.
    data: OnceLock<*mut [u16]>,
}

impl Samples {
    /// The first sample.
    #[inline(always)]
    fn start(&self) -> *mut u16 {
        match self.data.get() {
            Some(&data) => data.cast(),
            None => panic!("a picture is written only once it has memory"),
        }
    }

    fn take(&mut self) -> Option<Box<[u16]>> {
        // SAFETY: the pointer comes from `Box::into_raw` and is gone now, and
        // `&mut self` rules out slices borrowed from it.
        self.data.take().map(|data| unsafe { Box::from_raw(data) })
    }
}

impl Drop for Samples {
    fn drop(&mut self) {
        drop(self.take());
    }
}

/// What parsing a picture leaves for later ones.
pub struct Parsed {
    pub cdfs: Arc<Cdfs>,
    pub motion: Arc<Motion>,
    pub segments: Option<Arc<Grid<u8>>>,
}

pub struct Picture {
    pub hdr: FrameHeader,
    pub color: ColorConfig,
    planes: [Samples; 3],
    /// Samples of eight bits take a byte each.
    bytes: bool,
    parsed: OnceLock<Parsed>,
    /// Published once `parsed` is there.
    parsing: Progress,
    /// Luma rows that are final, and all of them once the picture is complete.
    progress: Progress,
    /// Why the picture is not complete.
    error: Mutex<Option<Error>>,
    pool: Arc<Pool>,
    /// The picture with film grain, until it is output.
    grained: Mutex<Option<Arc<Picture>>>,
}

/// What anything that refers to a picture ends in if that was not decoded.
pub const INCOMPLETE: Error = Error::Invalid("reference frame was not decoded");

// SAFETY: the pointers in `planes` are all that keeps a picture from being
// Send and Sync. They own their memory, like the boxes they come from, and are
// set once. The writer touches rows at or past the published count and readers
// only get rows before it. `Progress` promises that whoever sees the count sees
// the samples.
unsafe impl Send for Picture {}
unsafe impl Sync for Picture {}

impl Picture {
    pub fn new(hdr: FrameHeader, color: ColorConfig, pool: &Arc<Pool>) -> Picture {
        let bytes = color.bit_depth == 8;
        let planes = [0, 1, 2].map(|plane| {
            let (subx, suby) = if plane > 0 {
                (color.subsampling_x as usize, color.subsampling_y as usize)
            } else {
                (0, 0)
            };
            let used = plane < color.num_planes;
            let size = |luma: u32, sub: usize| {
                if used {
                    (luma as usize + sub) >> sub
                } else {
                    0
                }
            };
            // Blocks at the edges are predicted and transformed whole.
            let whole = |luma: u32, sub: usize| {
                if used {
                    (luma as usize).next_multiple_of(64) >> sub
                } else {
                    0
                }
            };
            let (stride, rows) = (
                whole(hdr.upscaled_width, subx),
                whole(hdr.frame_height, suby),
            );
            Samples {
                width: size(hdr.upscaled_width, subx),
                height: size(hdr.frame_height, suby),
                stride,
                rows,
                data: OnceLock::new(),
            }
        });
        Picture {
            hdr,
            color,
            planes,
            bytes,
            parsed: OnceLock::new(),
            parsing: Progress::new(),
            progress: Progress::new(),
            error: Mutex::new(None),
            pool: Arc::clone(pool),
            grained: Mutex::new(None),
        }
    }

    pub fn is_bytes(&self) -> bool {
        self.bytes
    }

    /// Width and height of a plane.
    pub fn size(&self, plane: usize) -> (usize, usize) {
        (self.planes[plane].width, self.planes[plane].height)
    }

    pub fn stride(&self, plane: usize) -> usize {
        self.planes[plane].stride
    }

    /// Rows of a plane as a slice.
    ///
    /// # Safety
    /// Nobody may write these rows as long as the result lives.
    unsafe fn slice<P: Pixel>(&self, plane: usize, rows: Range<usize>) -> &[P] {
        let samples = &self.planes[plane];
        assert!(rows.start <= rows.end && rows.end <= samples.rows);
        assert!(std::mem::size_of::<P>() == if self.bytes { 1 } else { 2 });
        let (start, len) = (rows.start * samples.stride, rows.len() * samples.stride);
        // SAFETY: in bounds of the buffer by the assertions, aligned since it
        // is one of `u16`, and shared by the contract.
        unsafe { std::slice::from_raw_parts(samples.start().cast::<P>().add(start), len) }
    }

    /// Rows of a plane as soon as they are final, with rows outside of the
    /// picture left out. `None` if they never will be.
    pub fn rows<P: Pixel>(&self, plane: usize, rows: Range<usize>) -> Option<&[P]> {
        let height = self.planes[plane].height;
        let end = rows.end.min(height);
        let suby = (plane > 0 && self.color.subsampling_y) as usize;
        if !self.progress.wait((end << suby).min(self.hdr.frame_height as usize)) {
            return None;
        }
        // SAFETY: rows before the published count are never written again.
        Some(unsafe { self.slice(plane, rows.start.min(end)..end) })
    }

    /// The picture as it is shown, with film grain if it has any. That may be
    /// made already.
    pub fn shown(self: &Arc<Self>) -> Arc<Picture> {
        self.take_grained()
            .or_else(|| self.with_grain())
            .unwrap_or_else(|| Arc::clone(self))
    }

    fn take_grained(&self) -> Option<Arc<Picture>> {
        let mut grained = self.grained.lock().unwrap_or_else(|e| e.into_inner());
        let ready = grained.take();
        if ready.is_some() {
            self.pool.grained.fetch_sub(1, Ordering::Relaxed);
        }
        ready
    }

    /// Makes the picture with film grain in advance, unless there are a few
    /// already that take up memory until it is their turn. All rows have to
    /// be published.
    pub fn prepare_grain(&self) {
        let waiting = &self.pool.grained;
        if waiting.fetch_add(1, Ordering::Relaxed) < Pool::GRAINED {
            if let Some(grained) = self.with_grain() {
                *self.grained.lock().unwrap_or_else(|e| e.into_inner()) = Some(grained);
                return;
            }
        }
        waiting.fetch_sub(1, Ordering::Relaxed);
    }

    fn with_grain(&self) -> Option<Arc<Picture>> {
        let params = self
            .hdr
            .film_grain
            .as_ref()
            .filter(|params| params.apply_grain)?;
        let picture = Arc::new(Picture::new(self.hdr.clone(), self.color, &self.pool));
        let mut writer = Writer::new(&picture);
        writer.allocate();
        let done = if self.bytes {
            self.add_grain::<u8>(params, &mut writer)
        } else {
            self.add_grain::<u16>(params, &mut writer)
        };
        writer.finish(done.ok_or(INCOMPLETE));
        done.map(|()| picture)
    }

    fn add_grain<P: Pixel>(&self, params: &FilmGrainParams, writer: &mut Writer) -> Option<()> {
        let mut from: [&[P]; 3] = [&[]; 3];
        for (plane, from) in from.iter_mut().enumerate() {
            *from = self.rows(plane, 0..self.planes[plane].height)?;
        }
        let stride = [0, 1, 2].map(|plane| self.planes[plane].stride);
        let (width, height) = self.size(0);
        let planes = grain::Planes {
            from,
            to: writer.planes(),
            stride,
            width,
            height,
        };
        grain::apply(planes, &self.color, params);
        Some(())
    }

    /// Whether decoding has ended, one way or the other.
    pub fn is_finished(&self) -> bool {
        self.progress.is_ended()
    }

    /// Waits for what later pictures need for parsing.
    pub fn parsed(&self) -> Result<&Parsed> {
        self.parsing.wait(Progress::ALL);
        self.parsed.get().ok_or(INCOMPLETE)
    }

    /// Waits for the end of decoding and returns the error it ended with.
    pub fn finish(&self) -> Result<()> {
        if self.progress.wait(Progress::ALL) {
            return Ok(());
        }
        let error = self.error.lock().unwrap_or_else(|e| e.into_inner());
        Err(error.clone().unwrap_or(INCOMPLETE))
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        self.take_grained();
        for plane in &mut self.planes {
            if let Some(buffer) = plane.take() {
                self.pool.give(buffer);
            }
        }
    }
}

/// The right to write a picture. There is one for each, and dropping it ends
/// the picture, so that nobody waits for a thread that has given up.
pub struct Writer {
    picture: Arc<Picture>,
    published: usize,
}

impl Writer {
    pub fn new(picture: &Arc<Picture>) -> Writer {
        Writer {
            picture: Arc::clone(picture),
            published: 0,
        }
    }

    pub fn picture(&self) -> &Picture {
        &self.picture
    }

    /// Gives the picture its memory, which has to happen before anything is
    /// written. Waiting with that until the frame is parsed saves the memory
    /// of a few pictures with several threads.
    pub fn allocate(&self) {
        let picture = &*self.picture;
        for samples in &picture.planes {
            let len = samples.stride * samples.rows;
            let len = if picture.bytes { len.div_ceil(2) } else { len };
            samples
                .data
                .get_or_init(|| Box::into_raw(picture.pool.take(len)));
        }
    }

    /// The first row of a plane that is not published.
    pub fn first_row(&self, plane: usize) -> usize {
        self.published >> (plane > 0 && self.picture.color.subsampling_y) as usize
    }

    /// The rows of each plane that are not published.
    pub fn planes<P: Pixel>(&mut self) -> [&mut [P]; 3] {
        let picture = &*self.picture;
        assert!(std::mem::size_of::<P>() == if picture.bytes { 1 } else { 2 });
        [0, 1, 2].map(|plane| {
            let samples = &picture.planes[plane];
            let first = self.first_row(plane).min(samples.rows);
            let start = first * samples.stride;
            let len = (samples.rows - first) * samples.stride;
            // SAFETY: in bounds and aligned as in `slice`. A picture has one
            // writer, borrowed mutably for as long as the slices live, the
            // planes are separate buffers, and readers only get rows before
            // `published`.
            unsafe { std::slice::from_raw_parts_mut(samples.start().cast::<P>().add(start), len) }
        })
    }

    pub fn publish_parsed(&self, parsed: Parsed) {
        let _ = self.picture.parsed.set(parsed);
        self.picture.parsing.publish(Progress::ALL);
    }

    /// Makes all luma rows before `rows`, and the chroma rows that go with
    /// them, available to readers.
    pub fn publish(&mut self, rows: usize) {
        assert!(rows >= self.published && rows != Progress::ALL);
        self.published = rows;
        self.picture.progress.publish(rows);
    }

    /// Ends the picture, with the reason if it is not complete.
    pub fn finish(mut self, result: Result<()>) {
        self.end(result);
    }

    fn end(&mut self, result: Result<()>) {
        self.published = Progress::ALL;
        match result {
            Ok(()) => self.picture.progress.publish(Progress::ALL),
            Err(error) => {
                *self.picture.error.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
            }
        }
        self.picture.parsing.end();
        self.picture.progress.end();
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if self.published != Progress::ALL {
            self.end(Err(Error::Invalid("frame was not completed")));
        }
    }
}
