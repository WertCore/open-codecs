//! Reference pictures shared between decoding threads.
//!
//! With frame threading a picture is still being decoded while later
//! pictures already predict from it. Each decoding thread writes only
//! its own private [`Picture`]. Once rows are final (reconstructed and
//! deblocked), it copies them here and publishes the new row count.
//! Readers wait until the rows they need are published, then read only
//! that published prefix, which is never written again. Readers and
//! the writer therefore never touch the same bytes concurrently, and no
//! reference to unpublished memory is ever formed.
//!
//! A picture that fails keeps the rows it had published and never
//! publishes more: a reader waiting for any other row gets an error, not
//! samples nobody decoded. Frames inferred for a `frame_num` gap are
//! pictures that failed before their first row, so they need no storage.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use crate::error::{Error, Result};
use crate::mbinfo::MbInfo;
use crate::picture::{Picture, PlaneRef};

/// One plane's storage inside the shared picture: raw base pointer,
/// width and height. The pointer stays valid for the picture's lifetime
/// because the owning `Vec` is never resized.
#[derive(Clone, Copy)]
struct Raw {
    ptr: *mut u8,
    width: usize,
    height: usize,
}

pub struct SharedPicture {
    pub id: i32,
    pub width: usize,
    pub height: usize,
    pub chroma_format_idc: u32,
    pic: UnsafeCell<Picture>,
    planes: [Raw; 3],
    /// Published luma / chroma lines. Final once `done` is set.
    luma_lines: AtomicUsize,
    chroma_lines: AtomicUsize,
    /// Decoding has ended, successfully or not.
    done: AtomicBool,
    /// Macroblock info, published a macroblock row at a time like the
    /// samples. `info_ptr` points into the allocation of `infos`, which
    /// is never resized; its entries are initialised by publishing, so
    /// the vector's own length stays 0 for a pending picture.
    #[allow(dead_code)] // owns the storage `info_ptr` points into
    infos: UnsafeCell<Vec<MbInfo>>,
    info_ptr: *mut MbInfo,
    width_mbs: usize,
    info_rows: AtomicUsize,
    error: Mutex<Option<Error>>,
    lock: Mutex<()>,
    cv: Condvar,
}

impl std::fmt::Debug for SharedPicture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedPicture")
            .field("id", &self.id)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("luma_lines", &self.luma_lines.load(Ordering::Relaxed))
            .field("done", &self.done.load(Ordering::Relaxed))
            .finish()
    }
}

// SAFETY: the planes are written only by `publish` / `finish`, through
// `planes`, into lines beyond the published counts, and only before
// those counts are released. Readers form slices of published lines
// only, after an acquire load of the counts. Everything else is
// immutable or synchronised by atomics and mutexes.
unsafe impl Send for SharedPicture {}
unsafe impl Sync for SharedPicture {}

impl SharedPicture {
    /// `lines` and `info_rows` of `pic` and `infos` are already final.
    fn build(
        mut pic: Picture,
        lines: (usize, usize),
        done: bool,
        mut infos: Vec<MbInfo>,
        info_rows: usize,
        error: Option<Error>,
    ) -> SharedPicture {
        let raw = |p: &mut crate::picture::Plane| Raw {
            ptr: p.data.as_mut_ptr(),
            width: p.width,
            height: p.height,
        };
        let planes = [raw(&mut pic.y), raw(&mut pic.u), raw(&mut pic.v)];
        let width_mbs = pic.width / 16;
        assert!(infos.len() >= info_rows * width_mbs);
        let info_ptr = infos.as_mut_ptr();
        SharedPicture {
            id: pic.id,
            width: pic.width,
            height: pic.height,
            chroma_format_idc: pic.chroma_format_idc,
            planes,
            pic: UnsafeCell::new(pic),
            luma_lines: AtomicUsize::new(lines.0),
            chroma_lines: AtomicUsize::new(lines.1),
            done: AtomicBool::new(done),
            infos: UnsafeCell::new(infos),
            info_ptr,
            width_mbs,
            info_rows: AtomicUsize::new(info_rows),
            error: Mutex::new(error),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    /// A fully decoded picture; its macroblock info becomes the
    /// co-located data for direct prediction.
    pub fn complete(mut pic: Picture) -> SharedPicture {
        let infos = std::mem::take(&mut pic.mb_infos);
        let lines = (pic.y.height, pic.u.height);
        let mbs = (pic.width / 16) * (pic.height / 16);
        let rows = if infos.len() >= mbs {
            pic.height / 16
        } else {
            0
        };
        Self::build(pic, lines, true, infos, rows, None)
    }

    /// A picture whose decoding failed with `error` after `lines` luma /
    /// chroma lines and `info_rows` macroblock rows were final.
    pub fn failed(
        mut pic: Picture,
        lines: (usize, usize),
        info_rows: usize,
        error: Error,
    ) -> SharedPicture {
        let infos = std::mem::take(&mut pic.mb_infos);
        Self::build(pic, lines, true, infos, info_rows, Some(error))
    }

    /// A "non-existing" frame inferred for a gap in frame_num (8.2.5.2):
    /// it takes part in reference marking and list construction, but no
    /// conforming stream predicts from it, so it holds no samples and
    /// predicting from it is an error.
    pub fn non_existing(
        id: i32,
        width: usize,
        height: usize,
        chroma_format_idc: u32,
    ) -> SharedPicture {
        let (sub_w, sub_h) = Picture::subsampling(chroma_format_idc);
        let mut pic = Picture::new(0, 0, 0, 0, 8, chroma_format_idc);
        pic.id = id;
        let mut s = Self::build(pic, (0, 0), true, Vec::new(), 0, None);
        // The geometry is the real one, so waiting for any row reports
        // that it is missing; no line is ever published from the empty
        // storage.
        (s.width, s.height, s.width_mbs) = (width, height, width / 16);
        (s.planes[0].width, s.planes[0].height) = (width, height);
        if chroma_format_idc != 0 {
            for p in &mut s.planes[1..] {
                (p.width, p.height) = (width.div_ceil(sub_w), height.div_ceil(sub_h));
            }
        }
        s
    }

    /// An empty picture of the given geometry, filled by `publish`.
    pub fn pending(template: &Picture) -> SharedPicture {
        let mut pic = Picture::new(
            template.width,
            template.height,
            template.visible_width,
            template.visible_height,
            template.bit_depth,
            template.chroma_format_idc,
        );
        pic.poc = template.poc;
        pic.crop_left = template.crop_left;
        pic.crop_top = template.crop_top;
        pic.id = template.id;
        let mbs = (template.width / 16) * (template.height / 16);
        Self::build(pic, (0, 0), false, Vec::with_capacity(mbs), 0, None)
    }

    fn copy_lines(&self, src: &Picture, from: (usize, usize), to: (usize, usize)) {
        let planes = [(&src.y, 0), (&src.u, 1), (&src.v, 2)];
        for (plane, i) in planes {
            let (a, b) = if i == 0 {
                (from.0, to.0)
            } else {
                (from.1, to.1)
            };
            let dst = self.planes[i];
            if b <= a || dst.width == 0 {
                continue;
            }
            assert!(
                plane.width == dst.width && b <= dst.height && plane.data.len() >= b * dst.width
            );
            let n = (b - a) * dst.width;
            // SAFETY: lines a..b lie beyond the published count, so no
            // reader has formed a reference to them; `dst` points at a
            // live allocation of height*width bytes, and b <= height.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    plane.data.as_ptr().add(a * dst.width),
                    dst.ptr.add(a * dst.width),
                    n,
                );
            }
        }
    }

    /// Copy newly final lines from the decoding thread's picture and
    /// release them to readers.
    pub fn publish(&self, src: &Picture, luma: usize, chroma: usize) {
        let from = (
            self.luma_lines.load(Ordering::Relaxed),
            self.chroma_lines.load(Ordering::Relaxed),
        );
        let to = (
            luma.min(self.planes[0].height).max(from.0),
            chroma.min(self.planes[1].height).max(from.1),
        );
        if to == from {
            return;
        }
        self.copy_lines(src, from, to);
        self.luma_lines.store(to.0, Ordering::Release);
        self.chroma_lines.store(to.1, Ordering::Release);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }

    /// Copy the macroblock info of newly complete rows and release it.
    pub fn publish_infos(&self, src: &[MbInfo], rows: usize) {
        let w = self.width_mbs;
        let total = if w == 0 { 0 } else { self.height / 16 };
        let from = self.info_rows.load(Ordering::Relaxed);
        let to = rows.min(total);
        if to <= from || src.len() < to * w {
            return;
        }
        // SAFETY: rows from..to are beyond the published count, so no
        // reader references them; the allocation holds total*w entries.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr().add(from * w),
                self.info_ptr.add(from * w),
                (to - from) * w,
            );
        }
        self.info_rows.store(to, Ordering::Release);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }

    /// Publish the whole, successfully decoded picture.
    pub fn finish(&self, src: &Picture, infos: &[MbInfo]) {
        self.publish(src, usize::MAX, usize::MAX);
        self.publish_infos(infos, usize::MAX);
        self.end();
    }

    /// Decoding failed. Rows published so far stay valid; everyone
    /// waiting for another one is released with an error.
    pub fn fail(&self, error: Error) {
        *self.error.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
        self.end();
    }

    fn end(&self) {
        self.done.store(true, Ordering::Release);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }

    /// Block until `ready()` holds, or fail if decoding ends without it.
    #[inline]
    fn wait_for(&self, ready: impl Fn() -> bool) -> Result<()> {
        if ready() {
            return Ok(());
        }
        self.wait_slow(&ready)
    }

    #[cold]
    #[inline(never)]
    fn wait_slow(&self, ready: &dyn Fn() -> bool) -> Result<()> {
        // `done` is read before `ready`: the published counts are final
        // once it is set, so a row missing then never arrives.
        let check = || {
            let done = self.done.load(Ordering::Acquire);
            if ready() {
                Some(Ok(()))
            } else if done {
                Some(Err(Error::Invalid(
                    "prediction from a picture that is missing or failed to decode",
                )))
            } else {
                None
            }
        };
        let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(r) = check() {
                return r;
            }
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Block until `luma` luma and `chroma` chroma lines are published
    /// (at most the plane's height). Fails if decoding ended before.
    #[inline]
    pub fn wait(&self, luma: usize, chroma: usize) -> Result<()> {
        let luma = luma.min(self.planes[0].height);
        let chroma = chroma.min(self.planes[1].height);
        self.wait_for(|| {
            self.luma_lines.load(Ordering::Acquire) >= luma
                && self.chroma_lines.load(Ordering::Acquire) >= chroma
        })
    }

    /// Block until decoding has ended, successfully or not.
    pub fn wait_done(&self) {
        let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while !self.done.load(Ordering::Acquire) {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The published prefix of plane `i` (0 = Y, 1 = Cb, 2 = Cr).
    pub fn plane(&self, i: usize) -> PlaneRef<'_> {
        let r = self.planes[i];
        let lines = if i == 0 {
            &self.luma_lines
        } else {
            &self.chroma_lines
        };
        let n = lines.load(Ordering::Acquire).min(r.height);
        // SAFETY: lines 0..n were written before the release store that
        // the acquire load above observed, and are never written again.
        let data = if r.width == 0 || n == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(r.ptr, n * r.width) }
        };
        PlaneRef {
            data,
            width: r.width,
            height: r.height,
        }
    }

    /// Macroblock info of macroblock `addr`, once its row is published.
    /// Fails if decoding ended before that row.
    pub fn info(&self, addr: usize) -> Result<&MbInfo> {
        let w = self.width_mbs;
        if addr >= w * (self.height / 16) {
            return Err(Error::Invalid("collocated picture size mismatch"));
        }
        let row = addr / w;
        self.wait_for(|| self.info_rows.load(Ordering::Acquire) > row)?;
        // SAFETY: entry `addr` lies in a published row, so it was written
        // before the count was released and is never written again.
        Ok(unsafe { &*self.info_ptr.add(addr) })
    }

    /// The decoding error, reported once.
    pub fn take_error(&self) -> Option<Error> {
        self.error.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// The finished picture. Waits for decoding to complete.
    pub fn picture(&self) -> &Picture {
        self.wait_done();
        // SAFETY: after `done`, nothing writes the picture any more.
        unsafe { &*self.pic.get() }
    }

    /// Take the finished picture out.
    pub fn into_picture(self) -> Picture {
        self.pic.into_inner()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn filled(v: u8) -> Picture {
        let mut p = Picture::new(16, 32, 16, 32, 8, 1);
        p.y.data.fill(v);
        p
    }

    #[test]
    fn failure_releases_waiters_with_an_error() {
        let src = filled(7);
        let pic = Arc::new(SharedPicture::pending(&src));
        pic.publish(&src, 13, 7);
        let reader = {
            let pic = pic.clone();
            std::thread::spawn(move || pic.wait(14, 7))
        };
        let info_reader = {
            let pic = pic.clone();
            std::thread::spawn(move || pic.info(0).map(|_| ()))
        };
        pic.fail(Error::Invalid("damaged"));
        assert!(reader.join().unwrap().is_err());
        assert!(info_reader.join().unwrap().is_err());
        // What was final before the failure stays readable, and nothing
        // else becomes visible.
        assert!(pic.wait(13, 7).is_ok());
        assert_eq!(pic.plane(0).data, &[7u8; 13 * 16][..]);
        assert_eq!(pic.take_error(), Some(Error::Invalid("damaged")));
    }

    #[test]
    fn finish_publishes_everything() {
        let src = filled(9);
        let pic = SharedPicture::pending(&src);
        pic.finish(&src, &[MbInfo::default(); 2]);
        assert!(pic.wait(usize::MAX, usize::MAX).is_ok());
        assert_eq!(pic.plane(0).data.len(), 16 * 32);
        assert!(pic.info(1).is_ok());
        assert!(pic.info(2).is_err());
        assert_eq!(pic.take_error(), None);
    }

    #[test]
    fn non_existing_frames_have_geometry_but_no_samples() {
        let pic = SharedPicture::non_existing(3, 16, 32, 1);
        assert_eq!((pic.width, pic.height), (16, 32));
        assert!(pic.wait(1, 0).is_err());
        assert!(pic.wait(0, 1).is_err());
        assert!(pic.info(0).is_err());
        assert!(pic.plane(0).data.is_empty());
    }
}
