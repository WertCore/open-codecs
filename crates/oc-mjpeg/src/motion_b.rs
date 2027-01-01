//! Motion JPEG B of QuickTime: baseline frames without markers. A table of
//! offsets comes before each field, and its entropy-coded data have no zeros
//! stuffed in (QuickTime File Format, "Motion-JPEG").

use crate::error::{Error, Result};
use crate::marker::code;

/// Bytes of the table: ten numbers of 32 bits.
const TABLE: usize = 40;

/// True for a sample in this format.
pub fn is_motion_jpeg_b(sample: &[u8]) -> bool {
    sample.len() > TABLE && sample[..8] == *b"\0\0\0\0mjpg"
}

/// The same sample with the markers of an ordinary JPEG image, or of two.
pub fn from_motion_jpeg_b(sample: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(sample.len() + sample.len() / 64);
    let mut field = sample;
    loop {
        if !is_motion_jpeg_b(field) {
            return Err(Error::Malformed("Motion JPEG B field without its table"));
        }
        // After the tag: the sizes of the field without and with its padding, and
        // where the next one is, the tables, the headers and the data.
        let number = |n: usize| {
            let at = 8 + 4 * n;
            u32::from_be_bytes([field[at], field[at + 1], field[at + 2], field[at + 3]]) as usize
        };
        let [size, _, next, quant, huffman, frame, scan, data] = std::array::from_fn(number);
        out.extend([0xFF, code::SOI]);
        // Tables that did not change can be left out.
        for (marker, at) in [(code::DQT, quant), (code::DHT, huffman), (code::SOF0, frame), (code::SOS, scan)] {
            if at == 0 {
                continue;
            }
            let length = field.get(at..).and_then(|rest| rest.get(..2)).ok_or(Error::Truncated("segment length"))?;
            let length = usize::from(u16::from_be_bytes([length[0], length[1]]));
            let segment = field[at..].get(..length).ok_or(Error::Truncated("segment"))?;
            out.extend([0xFF, marker]);
            out.extend_from_slice(segment);
        }
        let end = size.min(field.len());
        let data = field.get(data..end).ok_or(Error::Truncated("entropy-coded segment"))?;
        for &byte in data {
            out.push(byte);
            if byte == 0xFF {
                out.push(0);
            }
        }
        out.extend([0xFF, code::EOI]);
        // A sample has two fields at most.
        if next == 0 || field.len() != sample.len() {
            return Ok(out);
        }
        field = field.get(next.max(TABLE)..).ok_or(Error::Truncated("second field"))?;
    }
}
