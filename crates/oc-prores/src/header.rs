//! ProRes frame header and slice-size table parsing.
//!
//! Layout (all integers big-endian), as written by encoders that follow
//! the Apple ProRes frame format and verified against oracle streams
//! produced by the FFmpeg `prores_ks` encoder (black-box testing only):
//!
//! - `u32 frame_size` — total frame size in bytes, including this field.
//! - `u32 'icpf'` — frame identifier.
//! - Frame header (`header_size` bytes counted from the header-size
//!   field itself, so the slice table starts at `8 + header_size`):
//!   - `u16 header_size`
//!   - 2 reserved bytes
//!   - `vendor[4]` (e.g. `Lavc`)
//!   - `u16 width`, `u16 height`
//!   - 1 byte whose top two bits are the chroma format
//!     (2 = 4:2:2, 3 = 4:4:4; other values are rejected by name —
//!     this covers the ProRes RAW chroma layouts)
//!   - 1 reserved byte
//!   - 1 byte bit-depth code (`value + 8` = bit depth; only the
//!     10-bit code 2 is accepted here, others are rejected by name)
//!   - 2 further bytes (ignored here)
//!   - 1 byte alpha channel type (0 = none; 1 and 2 were observed with
//!     8-bit and 16-bit alpha respectively in oracle streams)
//!   - 1 reserved byte, 1 further byte (ignored here)
//!   - when `header_size >= 148`: 64-byte luma and 64-byte chroma
//!     quantisation matrices (row-major 8x8), starting at frame
//!     offset 28
//!   - when `header_size == 20`: no matrices are embedded; decoding
//!     would need profile-default matrices and is rejected by name
//! - Slice-size table (8-byte header followed by `u16` sizes):
//!   - 1 byte (observed constant `0x40` in oracle streams; ignored)
//!   - `u32` total bytes from the table start to the end of the frame
//!   - `u16` number of slices
//!   - 1 byte (ignored)
//!   - one `u16` size per slice (each size includes the slice's own
//!     1-byte header)
//! - Slice data: per slice one header byte followed by the coded
//!   macroblock data. The header byte is constant (`0x30`) in every
//!   oracle slice probed; its quantiser mapping is not interpreted
//!   here (see the crate-level documentation for the gaps list).

use crate::error::{Error, Result};

/// Chroma sampling of a ProRes frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chroma {
    /// 4:2:2 (chroma format code 2).
    Yuv422,
    /// 4:4:4 (chroma format code 3).
    Yuv444,
}

impl Chroma {
    pub fn name(self) -> &'static str {
        match self {
            Chroma::Yuv422 => "422",
            Chroma::Yuv444 => "444",
        }
    }

    /// Horizontal/vertical chroma subsampling factors.
    pub fn subsampling(self) -> (usize, usize) {
        match self {
            Chroma::Yuv422 => (2, 1),
            Chroma::Yuv444 => (1, 1),
        }
    }
}

/// One slice of a frame: a horizontal strip of macroblocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceInfo {
    /// Slice size in bytes, including its 1-byte header.
    pub size: usize,
    /// Offset of the slice within the frame.
    pub offset: usize,
    /// Raw first byte of the slice (constant `0x30` in oracle streams).
    pub header_byte: u8,
}

/// Everything the frame header and slice table declare.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    /// Total frame size in bytes (the leading size field).
    pub frame_size: usize,
    /// Declared header size in bytes (counted from its own field).
    pub header_size: usize,
    /// Vendor tag bytes from the header.
    pub vendor: [u8; 4],
    pub width: u16,
    pub height: u16,
    pub chroma: Chroma,
    /// Bit depth (only 10 is accepted by the parser).
    pub bit_depth: u8,
    /// Alpha channel type byte from the header (0 = none).
    pub alpha_channel_type: u8,
    /// Luma quantisation matrix, when embedded in the header.
    pub luma_matrix: Option<[u8; 64]>,
    /// Chroma quantisation matrix, when embedded in the header.
    pub chroma_matrix: Option<[u8; 64]>,
    /// Slices declared by the slice-size table.
    pub slices: Vec<SliceInfo>,
}

impl FrameHeader {
    /// True when the frame carries an alpha plane.
    pub fn has_alpha(&self) -> bool {
        self.alpha_channel_type != 0
    }

    /// True when both quantisation matrices are embedded.
    pub fn has_matrices(&self) -> bool {
        self.luma_matrix.is_some() && self.chroma_matrix.is_some()
    }
}

fn be16(data: &[u8], off: usize) -> Result<u16> {
    let b = data
        .get(off..off + 2)
        .ok_or(Error::UnexpectedEof)?;
    Ok(u16::from_be_bytes([b[0], b[1]]))
}

fn be32(data: &[u8], off: usize) -> Result<u32> {
    let b = data
        .get(off..off + 4)
        .ok_or(Error::UnexpectedEof)?;
    Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// Parse and validate one ProRes frame header plus its slice table.
///
/// `data` must start at a frame boundary (the size field). Extra
/// trailing bytes beyond `frame_size` are ignored so concatenated
/// raw frames can be walked by the caller.
pub fn parse_frame(data: &[u8]) -> Result<FrameHeader> {
    if data.len() < 8 {
        return Err(Error::UnexpectedEof);
    }
    let frame_size = be32(data, 0)? as usize;
    if frame_size < 8 {
        return Err(Error::Invalid("frame size smaller than the frame tag"));
    }
    if data.len() < frame_size {
        return Err(Error::UnexpectedEof);
    }
    let frame = &data[..frame_size];
    if &frame[4..8] != b"icpf" {
        return Err(Error::Invalid("missing 'icpf' frame identifier"));
    }
    let header_size = be16(frame, 8)? as usize;
    // The basic header fields end at offset 28 (20 bytes from offset 8).
    if header_size < 20 || 8 + header_size > frame_size {
        return Err(Error::Decode(format!(
            "frame header size {header_size} does not fit in frame of {frame_size} bytes"
        )));
    }
    let mut vendor = [0u8; 4];
    vendor.copy_from_slice(&frame[12..16]);
    let width = be16(frame, 16)?;
    let height = be16(frame, 18)?;
    if width == 0 || height == 0 {
        return Err(Error::Invalid("zero frame dimension"));
    }
    let chroma_code = frame[20] >> 6;
    let chroma = match chroma_code {
        2 => Chroma::Yuv422,
        3 => Chroma::Yuv444,
        other => {
            return Err(Error::Unsupported(format!(
                "chroma format code {other} (only 4:2:2 code 2 and 4:4:4 code 3 are supported; \
                 other layouts include ProRes RAW)"
            )))
        }
    };
    let bit_depth_code = frame[22];
    if bit_depth_code != 2 {
        return Err(Error::Unsupported(format!(
            "bit depth code {bit_depth_code} (only 10-bit code 2 is supported; \
             other depths include ProRes RAW 12/16-bit)"
        )));
    }
    let alpha_channel_type = frame[25];
    if alpha_channel_type > 2 {
        return Err(Error::Unsupported(format!(
            "alpha channel type {alpha_channel_type} (only 0=none, 1 and 2 are known)"
        )));
    }

    let (luma_matrix, chroma_matrix) = if header_size >= 148 {
        let mut luma = [0u8; 64];
        let mut chroma_m = [0u8; 64];
        luma.copy_from_slice(&frame[28..92]);
        chroma_m.copy_from_slice(&frame[92..156]);
        (Some(luma), Some(chroma_m))
    } else {
        (None, None)
    };

    // Slice-size table at 8 + header_size.
    let table = 8 + header_size;
    if table + 8 > frame_size {
        return Err(Error::UnexpectedEof);
    }
    let total = be32(frame, table + 1)? as usize;
    if total != frame_size - table {
        return Err(Error::Decode(format!(
            "slice table total {total} does not match frame bytes after the header {}",
            frame_size - table
        )));
    }
    let count = be16(frame, table + 5)? as usize;
    if count == 0 {
        return Err(Error::Invalid("slice table declares zero slices"));
    }
    let sizes_off = table + 8;
    let data_off = sizes_off + 2 * count;
    if data_off > frame_size {
        return Err(Error::UnexpectedEof);
    }
    let mut slices = Vec::with_capacity(count);
    let mut offset = data_off;
    let mut sum = 0usize;
    for i in 0..count {
        let size = be16(frame, sizes_off + 2 * i)? as usize;
        if size == 0 {
            return Err(Error::Invalid("slice table declares a zero-size slice"));
        }
        sum += size;
        if offset + size > frame_size {
            return Err(Error::Decode(format!(
                "slice {i} ({size} bytes at {offset}) runs past the end of the frame"
            )));
        }
        slices.push(SliceInfo {
            size,
            offset,
            header_byte: frame[offset],
        });
        offset += size;
    }
    if sum + 8 + 2 * count != total {
        return Err(Error::Decode(format!(
            "slice sizes sum to {sum} but the slice table total is {total}"
        )));
    }

    Ok(FrameHeader {
        frame_size,
        header_size,
        vendor,
        width,
        height,
        chroma,
        bit_depth: 10,
        alpha_channel_type,
        luma_matrix,
        chroma_matrix,
        slices,
    })
}
