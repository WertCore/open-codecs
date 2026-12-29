//! NAL unit headers and Annex-B / length-delimited framing.

use crate::error::{Error, Result};

/// NAL unit types (H.264 Table 7-1).
pub const NAL_SLICE: u8 = 1;
pub const NAL_SLICE_IDR: u8 = 5;
pub const NAL_SEI: u8 = 6;
pub const NAL_SPS: u8 = 7;
pub const NAL_PPS: u8 = 8;
pub const NAL_AUD: u8 = 9;
pub const NAL_SPS_EXT: u8 = 13;
pub const NAL_SLICE_AUX: u8 = 19;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalHeader {
    pub nal_ref_idc: u8,
    pub nal_unit_type: u8,
}

impl NalHeader {
    pub fn parse(nal: &[u8]) -> Result<NalHeader> {
        if nal.is_empty() {
            return Err(Error::Invalid("empty NAL unit"));
        }
        let b = nal[0];
        if b & 0x80 != 0 {
            return Err(Error::Invalid("forbidden_zero_bit set"));
        }
        Ok(NalHeader {
            nal_ref_idc: (b >> 5) & 3,
            nal_unit_type: b & 31,
        })
    }
}

/// Split an Annex B byte stream into NAL units (without start codes).
pub fn split_annex_b(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i + 2 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i);
            i += 3;
        } else if i + 3 < data.len()
            && data[i] == 0
            && data[i + 1] == 0
            && data[i + 2] == 0
            && data[i + 3] == 1
        {
            starts.push(i);
            i += 4;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for (idx, &s) in starts.iter().enumerate() {
        let payload_start = if data[s + 2] == 1 { s + 3 } else { s + 4 };
        let end = if idx + 1 < starts.len() {
            let mut e = starts[idx + 1];
            // strip trailing zeros that belong to the next start code prefix
            while e > payload_start && data[e - 1] == 0 {
                e -= 1;
            }
            e
        } else {
            data.len()
        };
        if payload_start < end {
            out.push(&data[payload_start..end]);
        }
    }
    out
}

pub fn starts_annex_b(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}
