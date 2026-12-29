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

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use crate::error::Error;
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
    /// Published luma / chroma lines.
    luma_lines: AtomicUsize,
    chroma_lines: AtomicUsize,
    done: AtomicBool,
    /// Macroblock info, published a macroblock row at a time like the
    /// samples; `info_ptr` points into `infos`, which is never resized.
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
    fn build(
        mut pic: Picture,
        lines: (usize, usize),
        done: bool,
        mut infos: Vec<MbInfo>,
        info_rows: usize,
    ) -> SharedPicture {
        let raw = |p: &mut crate::picture::Plane| Raw {
            ptr: p.data.as_mut_ptr(),
            width: p.width,
            height: p.height,
        };
        let planes = [raw(&mut pic.y), raw(&mut pic.u), raw(&mut pic.v)];
        let width_mbs = pic.width / 16;
        // `info` indexes every macroblock of the picture, so the storage
        // always covers them all (inferred frames come without info).
        infos.resize(width_mbs * (pic.height / 16), MbInfo::default());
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
            error: Mutex::new(None),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    /// A fully decoded picture; its macroblock info becomes the
    /// co-located data for direct prediction.
    pub fn complete(mut pic: Picture) -> SharedPicture {
        let infos = std::mem::take(&mut pic.mb_infos);
        let lines = (pic.y.height, pic.u.height);
        let rows = pic.height / 16;
        Self::build(pic, lines, true, infos, rows)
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
        Self::build(pic, (0, 0), false, vec![MbInfo::default(); mbs], 0)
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

    /// Publish the whole picture, its macroblock info and the decoding
    /// outcome; waiting readers are released even after an error.
    pub fn finish(&self, src: Option<&Picture>, infos: Vec<MbInfo>, error: Option<Error>) {
        if let Some(src) = src {
            self.publish(src, usize::MAX, usize::MAX);
        }
        self.publish_infos(&infos, usize::MAX);
        if let Some(e) = error {
            *self.error.lock().unwrap_or_else(|e| e.into_inner()) = Some(e);
        }
        self.luma_lines
            .store(self.planes[0].height, Ordering::Release);
        self.chroma_lines
            .store(self.planes[1].height, Ordering::Release);
        self.info_rows.store(
            if self.width_mbs == 0 {
                0
            } else {
                self.height / 16
            },
            Ordering::Release,
        );
        self.done.store(true, Ordering::Release);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }

    fn ready(&self, luma: usize, chroma: usize) -> bool {
        self.done.load(Ordering::Acquire)
            || (self.luma_lines.load(Ordering::Acquire) >= luma
                && self.chroma_lines.load(Ordering::Acquire) >= chroma)
    }

    /// Block until `luma` luma and `chroma` chroma lines are published.
    pub fn wait(&self, luma: usize, chroma: usize) {
        let luma = luma.min(self.planes[0].height);
        let chroma = chroma.min(self.planes[1].height);
        if self.ready(luma, chroma) {
            return;
        }
        let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while !self.ready(luma, chroma) {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn wait_done(&self) {
        self.wait(usize::MAX, usize::MAX);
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
        let data = if r.width == 0 {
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
    pub fn info(&self, addr: usize) -> Option<&MbInfo> {
        let w = self.width_mbs;
        let total = if w == 0 { 0 } else { self.height / 16 };
        if addr >= w * total {
            return None;
        }
        let row = addr / w;
        let ready =
            || self.done.load(Ordering::Acquire) || self.info_rows.load(Ordering::Acquire) > row;
        if !ready() {
            let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            while !ready() {
                g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
        // SAFETY: entry `addr` lies in a published row (or the picture is
        // finished) and is never written again.
        Some(unsafe { &*self.info_ptr.add(addr) })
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
