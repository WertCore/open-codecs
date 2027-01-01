//! Minimal uncompressed AVI writer.
//!
//! Produces a single-stream RIFF/AVI file with BI_RGB 24 bit frames, which is
//! the most widely understood video form there is: every player from the
//! nineties onwards can open it, so a decoded preview needs no external
//! muxer and no codec support from the player.
//!
//! Layout written here:
//!
//! ```text
//! RIFF 'AVI '
//!   LIST 'hdrl'
//!     'avih' MainAVIHeader
//!     LIST 'strl'
//!       'strh' AVIStreamHeader
//!       'strf' BITMAPINFOHEADER
//!   LIST 'movi'
//!     '00db' frame 0
//!     '00db' frame 1 ...
//!   'idx1' index
//! ```
//!
//! Sizes and frame counts are patched once the last frame is written.

use std::io::{self, Seek, SeekFrom, Write};
use std::path::Path;

use crate::new_file::NewFile;

const AVIF_HASINDEX: u32 = 0x10;
const AVIIF_KEYFRAME: u32 = 0x10;

/// Converts one 8 bit 4:2:0 frame to bottom-up BGR24 and appends it.
pub struct AviWriter {
    out: NewFile,
    width: usize,
    height: usize,
    /// Bytes per output row including the DWORD alignment padding.
    row_bytes: usize,
    frames: u32,
    /// File offset of the RIFF size field.
    riff_size_at: u64,
    /// File offset of the 'movi' fourcc.
    movi_fourcc_at: u64,
    /// File offset of the movi LIST size field.
    movi_size_at: u64,
    /// File offset of dwTotalFrames inside 'avih'.
    avih_frames_at: u64,
    /// File offset of dwLength inside 'strh'.
    strh_length_at: u64,
    /// (offset relative to the 'movi' fourcc, size) of every frame chunk.
    index: Vec<(u32, u32)>,
}

impl AviWriter {
    /// Creates the file and writes a header for `width`x`height` at `fps`.
    pub fn create(path: &str, width: usize, height: usize, fps: f64) -> io::Result<AviWriter> {
        let mut out = NewFile::create(Path::new(path))?;
        let row_bytes = (width * 3 + 3) & !3;
        let frame_bytes = row_bytes * height;

        write_fourcc(&mut out, b"RIFF")?;
        let riff_size_at = 4;
        write_u32(&mut out, 0)?; // patched in finish()
        write_fourcc(&mut out, b"AVI ")?;

        // ---- hdrl ----
        // LIST header (8) + form (4) + avih (8 + 56) + strl LIST
        // (8 + form 4 + strh 8 + 56 + strf 8 + 40).
        write_fourcc(&mut out, b"LIST")?;
        write_u32(&mut out, 4 + (8 + 56) + (8 + 4 + 8 + 56 + 8 + 40))?;
        write_fourcc(&mut out, b"hdrl")?;

        // MainAVIHeader
        write_fourcc(&mut out, b"avih")?;
        write_u32(&mut out, 56)?;
        let micros = if fps > 0.0 { (1_000_000.0 / fps).round() as u32 } else { 0 };
        write_u32(&mut out, micros)?;
        write_u32(&mut out, (frame_bytes as u32).saturating_mul(25))?; // dwMaxBytesPerSec
        write_u32(&mut out, 0)?; // dwPaddingGranularity
        write_u32(&mut out, AVIF_HASINDEX)?;
        let avih_frames_at = out.stream_position()?;
        write_u32(&mut out, 0)?; // dwTotalFrames, patched
        write_u32(&mut out, 0)?; // dwInitialFrames
        write_u32(&mut out, 1)?; // dwStreams
        write_u32(&mut out, frame_bytes as u32)?; // dwSuggestedBufferSize
        write_u32(&mut out, width as u32)?;
        write_u32(&mut out, height as u32)?;
        for _ in 0..4 {
            write_u32(&mut out, 0)?; // dwReserved
        }

        // ---- strl ----
        write_fourcc(&mut out, b"LIST")?;
        write_u32(&mut out, 4 + 8 + 56 + 8 + 40)?;
        write_fourcc(&mut out, b"strl")?;

        // AVIStreamHeader
        write_fourcc(&mut out, b"strh")?;
        write_u32(&mut out, 56)?;
        write_fourcc(&mut out, b"vids")?;
        write_fourcc(&mut out, b"DIB ")?;
        write_u32(&mut out, 0)?; // dwFlags
        write_u16(&mut out, 0)?; // wPriority
        write_u16(&mut out, 0)?; // wLanguage
        write_u32(&mut out, 0)?; // dwInitialFrames
        write_u32(&mut out, 1)?; // dwScale
        write_u32(&mut out, fps.max(1.0).round() as u32)?; // dwRate
        write_u32(&mut out, 0)?; // dwStart
        let strh_length_at = out.stream_position()?;
        write_u32(&mut out, 0)?; // dwLength, patched
        write_u32(&mut out, frame_bytes as u32)?; // dwSuggestedBufferSize
        write_u32(&mut out, 0xFFFF_FFFF)?; // dwQuality
        write_u32(&mut out, 0)?; // dwSampleSize
        for _ in 0..4 {
            write_u16(&mut out, 0)?; // rcFrame
        }

        // BITMAPINFOHEADER
        write_fourcc(&mut out, b"strf")?;
        write_u32(&mut out, 40)?;
        write_u32(&mut out, 40)?; // biSize
        write_u32(&mut out, width as u32)?;
        write_u32(&mut out, height as u32)?; // positive: rows stored bottom-up
        write_u16(&mut out, 1)?; // biPlanes
        write_u16(&mut out, 24)?; // biBitCount
        write_u32(&mut out, 0)?; // BI_RGB
        write_u32(&mut out, frame_bytes as u32)?; // biSizeImage
        write_u32(&mut out, 0)?; // biXPelsPerMeter
        write_u32(&mut out, 0)?; // biYPelsPerMeter
        write_u32(&mut out, 0)?; // biClrUsed
        write_u32(&mut out, 0)?; // biClrImportant

        // ---- movi ----
        write_fourcc(&mut out, b"LIST")?;
        let movi_size_at = out.stream_position()?;
        write_u32(&mut out, 0)?; // patched in finish()
        let movi_fourcc_at = out.stream_position()?;
        write_fourcc(&mut out, b"movi")?;

        Ok(AviWriter {
            out,
            width,
            height,
            row_bytes,
            frames: 0,
            riff_size_at,
            movi_fourcc_at,
            movi_size_at,
            avih_frames_at,
            strh_length_at,
            index: Vec::new(),
        })
    }

    /// Appends one 8 bit 4:2:0 frame. `u` and `v` are half resolution.
    pub fn write_frame(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> io::Result<()> {
        let w = self.width;
        let h = self.height;
        let cw = w.div_ceil(2);
        let chunk_at = self.out.stream_position()?;
        write_fourcc(&mut self.out, b"00db")?;
        let size = (self.row_bytes * h) as u32;
        write_u32(&mut self.out, size)?;

        let mut row = vec![0u8; self.row_bytes];
        // BI_RGB with a positive height stores the bottom row first.
        for yy in (0..h).rev() {
            for x in 0..w {
                let (r, g, b) = rgb(y[yy * w + x], u[(yy / 2) * cw + x / 2], v[(yy / 2) * cw + x / 2]);
                row[x * 3] = b;
                row[x * 3 + 1] = g;
                row[x * 3 + 2] = r;
            }
            self.out.write_all(&row)?;
        }
        if size & 1 == 1 {
            self.out.write_all(&[0])?; // chunks are word aligned
        }
        self.index
            .push(((chunk_at - self.movi_fourcc_at) as u32, size));
        self.frames += 1;
        Ok(())
    }

    /// Patches the header counts and appends the index.
    pub fn finish(mut self) -> io::Result<()> {
        let end_of_movi = self.out.stream_position()?;
        let movi_size = (end_of_movi - self.movi_fourcc_at) as u32;

        write_fourcc(&mut self.out, b"idx1")?;
        write_u32(&mut self.out, (self.index.len() * 16) as u32)?;
        for (offset, size) in &self.index {
            write_fourcc(&mut self.out, b"00db")?;
            write_u32(&mut self.out, AVIIF_KEYFRAME)?;
            write_u32(&mut self.out, *offset)?;
            write_u32(&mut self.out, *size)?;
        }

        let file_end = self.out.stream_position()?;
        self.out.flush()?;
        self.out.seek(SeekFrom::Start(self.riff_size_at))?;
        write_u32(&mut self.out, (file_end - 8) as u32)?;
        self.out.seek(SeekFrom::Start(self.movi_size_at))?;
        write_u32(&mut self.out, movi_size)?;
        self.out.seek(SeekFrom::Start(self.avih_frames_at))?;
        write_u32(&mut self.out, self.frames)?;
        self.out.seek(SeekFrom::Start(self.strh_length_at))?;
        write_u32(&mut self.out, self.frames)?;
        self.out.flush()
    }
}

/// BT.709 limited range YCbCr to RGB, integer arithmetic.
#[inline]
fn rgb(y: u8, u: u8, v: u8) -> (u8, u8, u8) {
    let c = y as i32 - 16;
    let d = u as i32 - 128;
    let e = v as i32 - 128;
    let r = (298 * c + 459 * e + 128) >> 8;
    let g = (298 * c - 55 * d - 136 * e + 128) >> 8;
    let b = (298 * c + 541 * d + 128) >> 8;
    (
        r.clamp(0, 255) as u8,
        g.clamp(0, 255) as u8,
        b.clamp(0, 255) as u8,
    )
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u16<W: Write>(w: &mut W, v: u16) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_fourcc<W: Write>(w: &mut W, tag: &[u8; 4]) -> io::Result<()> {
    w.write_all(tag)
}
