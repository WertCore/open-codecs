//! VVC slice header (H.266 7.3.3).
//!
//! Coverage: the leading fields are parsed in syntax order:
//! `sh_picture_header_in_slice_header_flag`, the picture-header
//! prefix when the flag is set (see `picture::PictureHeader`), and
//! `sh_first_slice_segment_in_pic_flag` (only locatable when no\n//! inline picture header precedes it; with an inline PH the full\n//! PH syntax would first have to be parsed). The remainder of the slice
//! header (slice address, slice type, POC/reference signalling,
//! QP and loop-filter overrides, entry points, ...) and all slice
//! *data* (CABAC) are not parsed/decoded yet; VCL NALs are rejected
//! by the decoder with a named `Error::Unsupported`. See
//! `SliceHeader::trailing_syntax_parsed`.

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::Result;
use crate::nal::NalHeader;
use crate::picture::PictureHeader;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceHeader {
    pub picture_header_in_slice_header_flag: bool,
    /// PPS id from an inline picture header, when present.
    pub pic_parameter_set_id: Option<u32>,
    pub first_slice_segment_in_pic_flag: Option<bool>,
    /// False: slice-header tail and slice data are not parsed yet.
    pub trailing_syntax_parsed: bool,
    pub bits_consumed: usize,
}

impl SliceHeader {
    /// Parses the leading fields of `slice_header()` from a reader
    /// already positioned at its start.
    pub fn parse(r: &mut BitReader) -> Result<Self> {
        let picture_header_in_slice_header_flag = r.flag()?;
        let pic_parameter_set_id = if picture_header_in_slice_header_flag {
            Some(PictureHeader::parse(r)?.pic_parameter_set_id)
        } else {
            None
        };
        let first_slice_segment_in_pic_flag = if picture_header_in_slice_header_flag {
            None
        } else {
            Some(r.flag()?)
        };
        Ok(SliceHeader {
            picture_header_in_slice_header_flag,
            pic_parameter_set_id,
            first_slice_segment_in_pic_flag,
            trailing_syntax_parsed: false,
            bits_consumed: r.bit_pos(),
        })
    }

    /// Parses the slice-header prefix of a VCL NAL unit.
    pub fn parse_nal(nal: &[u8]) -> Result<Self> {
        let _header = NalHeader::parse(nal)?;
        let rbsp = ebsp_to_rbsp(&nal[2..]);
        let mut r = BitReader::new(&rbsp);
        Self::parse(&mut r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitreader::BitWriter;

    #[test]
    fn parses_inline_ph_first_slice() {
        let mut w = BitWriter::new();
        w.flag(true); // picture header in slice header
        w.ue(0); // ph_pic_parameter_set_id
        w.flag(true); // first slice in picture
        let mut nal = vec![0x00, 0x41]; // type 8 (IDR_N_LP), temporal 1
        nal.extend_from_slice(&w.finish_rbsp());
        let sh = SliceHeader::parse_nal(&nal).unwrap();
        assert!(sh.picture_header_in_slice_header_flag);
        assert_eq!(sh.pic_parameter_set_id, Some(0));
        assert_eq!(sh.first_slice_segment_in_pic_flag, None); // inline PH precedes it
        assert!(!sh.trailing_syntax_parsed);
    }

    #[test]
    fn parses_separate_ph_non_first_slice() {
        let mut w = BitWriter::new();
        w.flag(false); // separate PH NAL
        w.flag(false); // not first slice
        let mut nal = vec![0x00, 0x01]; // type 0 (TRAIL), temporal 1
        nal.extend_from_slice(&w.finish_rbsp());
        let sh = SliceHeader::parse_nal(&nal).unwrap();
        assert!(!sh.picture_header_in_slice_header_flag);
        assert_eq!(sh.pic_parameter_set_id, None);
        assert_eq!(sh.first_slice_segment_in_pic_flag, Some(false));
    }
}
