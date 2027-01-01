//! Frames shared between decoding threads.
//!
//! With frame threading a picture is still being decoded while later
//! pictures already predict from it. There is one copy of its samples. The
//! [`FrameWriter`] of the thread that decodes it holds the only right to
//! change them, and only below the rows that are final (reconstructed and
//! deblocked). Once more rows are final it publishes them, which hands them
//! to the readers for good: a reader waits until the rows it needs are
//! published and then sees only the published prefix. The writer's slices
//! and the readers' slices therefore never overlap.
//!
//! A picture that fails keeps the rows it had published and never
//! publishes more: a reader waiting for any other row gets an error, not
//! samples nobody decoded. Frames inferred for a `frame_num` gap are
//! pictures that failed before their first row, so they need no storage.
//!
//! Storage goes back to a [`Pool`] when the last user of a frame is gone,
//! so decoding settles into a fixed set of buffers.

use std::sync::{Arc, Mutex, MutexGuard};

use oc_threads::Progress;

use crate::error::{Error, Result};
use crate::mbinfo::Motion;
use crate::picture::{Picture, Plane, PlaneRef, Samples};

/// Everything about a frame but its contents.
#[derive(Clone, Debug, Default)]
pub struct FrameDesc {
    /// Coded size, a multiple of 16.
    pub width: usize,
    pub height: usize,
    pub visible_width: usize,
    pub visible_height: usize,
    pub crop_left: usize,
    pub crop_top: usize,
    /// 0 (monochrome) or 1 (4:2:0).
    pub chroma_format_idc: u32,
    /// As in [`Picture`].
    pub color: ([u8; 3], bool),
    /// Identity among the pictures the decoder holds at one time.
    pub id: u8,
}

impl FrameDesc {
    fn rows(&self) -> usize {
        self.height / 16
    }
    fn mbs(&self) -> usize {
        self.width / 16 * self.rows()
    }
    /// Width and height of plane `i`.
    fn plane_size(&self, i: usize) -> (usize, usize) {
        match (i, self.chroma_format_idc) {
            (0, _) => (self.width, self.height),
            (_, 0) => (0, 0),
            _ => (self.width / 2, self.height / 2),
        }
    }
    /// Luma and chroma lines that are final once `rows` macroblock rows are
    /// deblocked. Filtering the top edge of the next row still changes three
    /// luma lines and one chroma line of the last row, and reads one more of
    /// each, so those stay with the writer too.
    fn final_lines(&self, rows: usize) -> (usize, usize) {
        match rows {
            0 => (0, 0),
            r if r >= self.rows() => (self.height, self.plane_size(1).1),
            r => (
                16 * r - 4,
                if self.chroma_format_idc == 0 {
                    0
                } else {
                    8 * r - 2
                },
            ),
        }
    }
    /// Rows that have to be deblocked before these lines are final.
    fn rows_for(&self, luma: usize, chroma: usize) -> usize {
        ((luma + 4).div_ceil(16))
            .max((chroma + 2).div_ceil(8))
            .min(self.rows())
    }
}

#[derive(Default)]
struct Buffers {
    planes: [Vec<u8>; 3],
    motion: Vec<Motion>,
}

/// Frame storage waiting to be used again.
#[derive(Default)]
pub struct Pool(Mutex<Vec<Buffers>>);

impl Pool {
    fn take(&self, desc: &FrameDesc) -> Buffers {
        let size = |i| {
            let (w, h) = desc.plane_size(i);
            w * h
        };
        let mut free = lock(&self.0);
        // Buffers of another size are from before a change of resolution.
        free.retain(|b| {
            b.motion.len() == desc.mbs() && (0..3).all(|i| b.planes[i].len() == size(i))
        });
        free.pop().unwrap_or_else(|| Buffers {
            planes: [0, 1, 2].map(|i| vec![0; size(i)]),
            motion: vec![Motion::INTRA; desc.mbs()],
        })
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct SharedPicture {
    desc: FrameDesc,
    /// Bases of the planes and of the motion array inside `buffers`.
    planes: [*mut u8; 3],
    motion: *mut Motion,
    /// Owns the storage; touched again only when the picture is dropped.
    buffers: Buffers,
    pool: Option<Arc<Pool>>,
    /// Published macroblock rows. The samples of a row are final up to
    /// [`FrameDesc::final_lines`], its motion completely.
    /// It ends when decoding does, successfully or not.
    progress: Progress,
    error: Mutex<Option<Error>>,
}

// SAFETY: the memory behind `planes` and `motion` is written only through
// the one `FrameWriter`, in rows that are not published, and read by others
// only in published rows, whose contents `Progress` makes visible with their
// count. Everything else is immutable or synchronised.
unsafe impl Send for SharedPicture {}
unsafe impl Sync for SharedPicture {}

impl Drop for SharedPicture {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            lock(&pool.0).push(std::mem::take(&mut self.buffers));
        }
    }
}

impl std::fmt::Debug for SharedPicture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedPicture")
            .field("desc", &self.desc)
            .field("progress", &self.progress)
            .finish()
    }
}

impl SharedPicture {
    fn build(desc: FrameDesc, mut buffers: Buffers, pool: Option<Arc<Pool>>, done: bool) -> Self {
        let [y, u, v] = &mut buffers.planes;
        let progress = Progress::new();
        if done {
            progress.end();
        }
        SharedPicture {
            planes: [y.as_mut_ptr(), u.as_mut_ptr(), v.as_mut_ptr()],
            motion: buffers.motion.as_mut_ptr(),
            desc,
            buffers,
            pool,
            progress,
            error: Mutex::new(None),
        }
    }

    /// A frame to decode into and the only way to write to it.
    pub fn new(desc: FrameDesc, pool: &Arc<Pool>) -> (Arc<SharedPicture>, FrameWriter) {
        let buffers = pool.take(&desc);
        let frame = Arc::new(Self::build(desc, buffers, Some(pool.clone()), false));
        let writer = FrameWriter::new(frame.clone());
        (frame, writer)
    }

    /// A "non-existing" frame inferred for a gap in frame_num (8.2.5.2):
    /// it takes part in reference marking and list construction, but no
    /// conforming stream predicts from it, so it holds no samples and
    /// predicting from it is an error.
    pub fn non_existing(desc: FrameDesc) -> SharedPicture {
        Self::build(desc, Buffers::default(), None, true)
    }

    pub fn id(&self) -> u8 {
        self.desc.id
    }

    pub fn desc(&self) -> &FrameDesc {
        &self.desc
    }

    /// Block until `rows` rows are published. Fails if decoding ends first.
    #[inline]
    fn wait_rows(&self, rows: usize) -> Result<()> {
        if self.progress.wait(rows) {
            return Ok(());
        }
        Err(Error::Invalid(
            "prediction from a picture that is missing or failed to decode",
        ))
    }

    /// Block until the first `luma` luma and `chroma` chroma lines (at most
    /// the planes' heights) are final. Fails if decoding ends first.
    #[inline]
    pub fn wait(&self, luma: usize, chroma: usize) -> Result<()> {
        self.wait_rows(self.desc.rows_for(luma, chroma))
    }

    /// Whether decoding has ended, successfully or not.
    pub fn is_done(&self) -> bool {
        self.progress.is_ended()
    }

    /// Block until decoding has ended, successfully or not.
    pub fn wait_done(&self) {
        self.progress.wait_ended();
    }

    /// Wait for these lines like [`SharedPicture::wait`] and give the final
    /// lines of all planes.
    #[inline]
    pub fn wait_for_lines(&self, luma: usize, chroma: usize) -> Result<[PlaneRef<'_>; 3]> {
        self.wait(luma, chroma)?;
        Ok(self.planes())
    }

    /// The final lines of the planes Y, Cb and Cr.
    #[inline]
    pub fn planes(&self) -> [PlaneRef<'_>; 3] {
        let (luma, chroma) = self.desc.final_lines(self.progress.rows());
        [0, 1, 2].map(|i| {
            let (width, height) = self.desc.plane_size(i);
            let lines = if i == 0 { luma } else { chroma };
            // SAFETY: these lines were final before their rows were published,
            // which was seen above, and are never written again.
            // They lie within the plane, which `buffers` keeps alive; a
            // frame without storage never publishes a row, and an empty
            // vector's pointer will do for no lines.
            let data = unsafe { std::slice::from_raw_parts(self.planes[i], lines * width) };
            PlaneRef {
                data,
                width,
                height,
            }
        })
    }

    /// Motion of macroblock `addr`, once its row is published. Fails if
    /// decoding ends before that.
    #[inline]
    pub fn motion(&self, addr: usize) -> Result<&Motion> {
        if addr >= self.desc.mbs() {
            return Err(Error::Invalid("collocated picture size mismatch"));
        }
        self.wait_rows(addr / (self.desc.width / 16) + 1)?;
        // SAFETY: the entry lies in a published row, so it was written
        // before the count was released and is never written again.
        Ok(unsafe { &*self.motion.add(addr) })
    }

    /// The decoding error, reported once.
    pub fn take_error(&self) -> Option<Error> {
        lock(&self.error).take()
    }

    /// The finished picture as the caller sees it.
    pub fn picture(self: &Arc<Self>, poc: i32) -> Picture {
        let d = &self.desc;
        let plane = |i| {
            let (width, height) = d.plane_size(i);
            Plane {
                width,
                height,
                data: Samples::of(self, i),
            }
        };
        let (sub_w, sub_h) = Picture::subsampling(d.chroma_format_idc);
        Picture {
            width: d.width,
            height: d.height,
            visible_width: d.visible_width,
            visible_height: d.visible_height,
            crop_left: d.crop_left,
            crop_top: d.crop_top,
            bit_depth: 8,
            chroma_format_idc: d.chroma_format_idc,
            color: d.color,
            sub_w,
            sub_h,
            y: plane(0),
            u: plane(1),
            v: plane(2),
            poc,
            id: d.id as i32,
        }
    }
}

/// The part of a frame its writer may still change.
pub struct Unpublished<'a> {
    pub y: &'a mut [u8],
    pub c: [&'a mut [u8]; 2],
    /// Plane lines at which `y` and `c` start.
    pub luma_line: usize,
    pub chroma_line: usize,
    pub motion: &'a mut [Motion],
    /// Macroblock row at which `motion` starts.
    pub row: usize,
    /// Motion of the row before that, if there is one.
    pub above: &'a [Motion],
}

/// The right to write a frame. There is one per frame.
pub struct FrameWriter {
    frame: Arc<SharedPicture>,
    /// Published rows, as in the frame.
    rows: usize,
    rest: Rest,
}

/// What follows from the number of published rows: where the unpublished
/// part of each array starts and how long it is.
#[derive(Default)]
struct Rest {
    luma_line: usize,
    chroma_line: usize,
    luma: (usize, usize),
    chroma: (usize, usize),
    motion: (usize, usize),
    /// Macroblocks of the row before that: none for the first.
    above: usize,
}

impl Rest {
    fn new(d: &FrameDesc, rows: usize) -> Rest {
        let (luma_line, chroma_line) = d.final_lines(rows);
        let part = |i, line| {
            let (w, h) = d.plane_size(i);
            (line * w, (h - line) * w)
        };
        let done = rows * (d.width / 16);
        Rest {
            luma_line,
            chroma_line,
            luma: part(0, luma_line),
            chroma: part(1, chroma_line),
            motion: (done, d.mbs() - done),
            above: done.min(d.width / 16),
        }
    }
}

impl FrameWriter {
    fn new(frame: Arc<SharedPicture>) -> FrameWriter {
        let rest = Rest::new(&frame.desc, 0);
        FrameWriter {
            frame,
            rows: 0,
            rest,
        }
    }

    pub fn desc(&self) -> &FrameDesc {
        &self.frame.desc
    }

    /// Everything not published yet.
    #[inline]
    pub fn unpublished(&mut self) -> Unpublished<'_> {
        let f = &*self.frame;
        let rest = &self.rest;
        // SAFETY: `rest` divides the planes and the motion, which the frame
        // keeps alive, where the published part ends. Readers only form
        // slices before that. There is one writer and these slices borrow it
        // mutably, so nothing else refers to their contents while they live.
        let samples = |i: usize, (start, len): (usize, usize)| unsafe {
            std::slice::from_raw_parts_mut(f.planes[i].add(start), len)
        };
        let (start, len) = rest.motion;
        Unpublished {
            y: samples(0, rest.luma),
            c: [samples(1, rest.chroma), samples(2, rest.chroma)],
            luma_line: rest.luma_line,
            chroma_line: rest.chroma_line,
            // SAFETY: as above.
            motion: unsafe { std::slice::from_raw_parts_mut(f.motion.add(start), len) },
            row: self.rows,
            // SAFETY: published, so by now it can only be read.
            above: unsafe {
                std::slice::from_raw_parts(f.motion.add(start - rest.above), rest.above)
            },
        }
    }

    /// Release the first `rows` macroblock rows, which are deblocked, to the
    /// readers.
    pub fn publish(&mut self, rows: usize) {
        let rows = rows.min(self.frame.desc.rows());
        if rows > self.rows {
            self.rows = rows;
            self.rest = Rest::new(&self.frame.desc, rows);
            self.frame.progress.publish(rows);
        }
    }

    /// Decoding is over. If it failed, the rows published so far stay valid
    /// and everyone waiting for another one is released with an error.
    pub fn end(self, error: Option<Error>) {
        *lock(&self.frame.error) = error;
        // Dropping the writer marks the picture as done.
    }
}

impl Drop for FrameWriter {
    fn drop(&mut self) {
        if std::thread::panicking() {
            *lock(&self.frame.error) = Some(Error::Decode("decoding thread panicked".into()));
        }
        self.frame.progress.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(width: usize, height: usize) -> FrameDesc {
        FrameDesc {
            width,
            height,
            visible_width: width,
            visible_height: height,
            chroma_format_idc: 1,
            ..FrameDesc::default()
        }
    }

    #[test]
    fn failure_releases_waiters_with_an_error() {
        let (pic, mut w) = SharedPicture::new(desc(16, 48), &Arc::default());
        w.unpublished().y.fill(7);
        w.publish(1);
        let reader = {
            let pic = pic.clone();
            std::thread::spawn(move || pic.wait(13, 6))
        };
        let motion_reader = {
            let pic = pic.clone();
            std::thread::spawn(move || pic.motion(1).map(|_| ()))
        };
        w.end(Some(Error::Invalid("damaged")));
        assert!(reader.join().unwrap().is_err());
        assert!(motion_reader.join().unwrap().is_err());
        // What was final before the failure stays readable, and nothing
        // else becomes visible.
        assert!(pic.wait(12, 6).is_ok());
        assert!(pic.motion(0).is_ok());
        assert_eq!(pic.planes()[0].data, &[7u8; 12 * 16][..]);
        assert_eq!(pic.take_error(), Some(Error::Invalid("damaged")));
    }

    #[test]
    fn readers_and_writer_split_the_frame() {
        let (pic, mut w) = SharedPicture::new(desc(32, 48), &Arc::default());
        for rows in 0..=3 {
            w.publish(rows);
            let rest = w.unpublished();
            assert_eq!(pic.planes()[0].data.len() + rest.y.len(), 32 * 48);
            assert_eq!(pic.planes()[1].data.len() + rest.c[0].len(), 16 * 24);
            assert_eq!(rest.luma_line, [0, 12, 28, 48][rows]);
            assert_eq!(rest.chroma_line, [0, 6, 14, 24][rows]);
            assert_eq!((rest.row, rest.motion.len()), (rows, 2 * (3 - rows)));
        }
        w.end(None);
        assert!(pic.wait(usize::MAX - 16, usize::MAX - 8).is_ok());
        assert!(pic.motion(5).is_ok() && pic.motion(6).is_err());
        assert_eq!(pic.take_error(), None);
    }

    #[test]
    fn a_reader_sees_every_row_it_waited_for() {
        let pool = Arc::default();
        for round in 0..50u8 {
            let (pic, mut w) = SharedPicture::new(desc(16, 16 * 20), &pool);
            let readers: Vec<_> = (0..4)
                .map(|_| {
                    let pic = pic.clone();
                    std::thread::spawn(move || {
                        for line in 1..=320 {
                            pic.wait(line, 0).unwrap();
                            assert_eq!(pic.planes()[0].data[line * 16 - 1], round);
                        }
                    })
                })
                .collect();
            for rows in 1..=20 {
                w.unpublished().y.fill(round);
                w.publish(rows);
            }
            w.end(None);
            readers.into_iter().for_each(|r| r.join().unwrap());
        }
    }

    #[test]
    fn storage_is_used_again() {
        let pool = Arc::default();
        let (a, w) = SharedPicture::new(desc(16, 16), &pool);
        let base = a.planes[0];
        drop((a, w));
        let (b, _w) = SharedPicture::new(desc(16, 16), &pool);
        assert_eq!(b.planes[0], base);
        // Another size gets its own, and the old storage is given up.
        let _c = SharedPicture::new(desc(32, 16), &pool);
        assert!(lock(&pool.0).is_empty());
    }

    #[test]
    fn non_existing_frames_have_geometry_but_no_samples() {
        let pic = SharedPicture::non_existing(desc(16, 32));
        assert_eq!((pic.desc().width, pic.desc().height), (16, 32));
        assert!(pic.wait(1, 0).is_err());
        assert!(pic.wait(0, 1).is_err());
        assert!(pic.motion(0).is_err());
        assert!(pic.planes()[0].data.is_empty());
    }
}
