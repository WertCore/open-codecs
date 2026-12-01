//! Slice segment header parsing (prefix part shared by the decoder and tools).

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::Result;
use crate::nal::NalHeader;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceType {
    B,
    P,
    I,
}

impl SliceType {
    pub fn from_code(code: u32) -> SliceType {
        match code {
            0 => SliceType::B,
            1 => SliceType::P,
            _ => SliceType::I,
        }
    }

    pub fn letter(&self) -> char {
        match self {
            SliceType::B => 'B',
            SliceType::P => 'P',
            SliceType::I => 'I',
        }
    }
}

#[derive(Debug, Clone)]
pub struct SlicePrefix {
    pub first_slice_segment_in_pic: bool,
    pub pps_id: u32,
    pub slice_type: Option<SliceType>,
    pub no_output_of_prior_pics: bool,
}

/// Parses the beginning of a slice segment header. The dependent segment flag
/// comes from the PPS named by the slice, so only the first slice of a picture
/// can be parsed without knowing the tile layout.
pub fn parse_slice_prefix(
    nal: &[u8],
    dependent_enabled: bool,
    num_extra_slice_header_bits: u8,
) -> Result<SlicePrefix> {
    let header = NalHeader::parse(nal).ok_or(crate::Error::UnexpectedEof)?;
    let rbsp = ebsp_to_rbsp(nal);
    let mut r = BitReader::new(&rbsp);
    r.skip(16)?;
    let first_slice_segment_in_pic = r.flag()?;
    let is_irap = crate::nal::is_irap(header.nal_unit_type);
    let mut no_output_of_prior_pics = false;
    if is_irap {
        no_output_of_prior_pics = r.flag()?;
    }
    let pps_id = r.ue()?;
    if !first_slice_segment_in_pic {
        return Ok(SlicePrefix {
            first_slice_segment_in_pic,
            pps_id,
            slice_type: None,
            no_output_of_prior_pics,
        });
    }
    let _ = dependent_enabled;
    for _ in 0..num_extra_slice_header_bits {
        r.skip(1)?;
    }
    let slice_type = Some(SliceType::from_code(r.ue()?));
    Ok(SlicePrefix {
        first_slice_segment_in_pic,
        pps_id,
        slice_type,
        no_output_of_prior_pics,
    })
}
