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
    // Positions after each 00 00 01.
    let mut starts: Vec<usize> = Vec::new();
    let mut i = 2;
    while let Some(&byte) = data.get(i) {
        if byte == 0 {
            i += 1;
            continue;
        }
        if byte == 1 && data[i - 1] == 0 && data[i - 2] == 0 {
            starts.push(i + 1);
        }
        // This byte is not zero, so neither of the next two ends a start
        // code.
        i += 3;
    }
    let mut out = Vec::with_capacity(starts.len());
    for (idx, &start) in starts.iter().enumerate() {
        let end = match starts.get(idx + 1) {
            // Zeros before a start code belong to it.
            Some(&next) => {
                let unit = &data[start..next - 3];
                start
                    + unit
                        .iter()
                        .rposition(|&b| b != 0)
                        .map_or(0, |last| last + 1)
            }
            None => data.len(),
        };
        if start < end {
            out.push(&data[start..end]);
        }
    }
    out
}

pub fn starts_annex_b(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annex_b_units() {
        let data = [
            9, 0, 0, 0, 1, 7, 0, 0, 3, 0, 0, 0, 0, 1, 8, 0, 0, 1, 0, 0, 1, 5, 1, 0, 0,
        ];
        let want: [&[u8]; 3] = [&[7, 0, 0, 3], &[8], &[5, 1, 0, 0]];
        assert_eq!(split_annex_b(&data), want);
        assert!(split_annex_b(&[0, 0]).is_empty());
        assert!(split_annex_b(&[0, 0, 1]).is_empty());
    }
}
