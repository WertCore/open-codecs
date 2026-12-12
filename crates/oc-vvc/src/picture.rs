//! VVC picture header (H.266 7.3.2.5).
//!
//! Coverage: the leading `ph_pic_parameter_set_id` field is parsed.
//! The remainder of the picture header syntax (GDR flag, inter/intra
//! slice-allowed flags, entropy-coding-sync flag, POC MSB/LSB and
//! extra bits, reference picture list signalling, QP/deblocking/
//! SAO/ALF/LMCS-related fields and the tail) is not parsed yet; see
//! `PictureHeader::trailing_syntax_parsed`. Parsing more would
//! require the SPS tail (subpicture, reference-picture-list and
//! extra-bits signalling) that `param::Sps` does not yet cover, and
//! guessing at that tail from memory would risk silently misparsing
//! real streams, so it is left unparsed and flagged.

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::Result;
use crate::nal::{NalHeader, NAL_PH};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PictureHeader {
    pub pic_parameter_set_id: u32,
    /// False: only the leading field above is parsed so far.
    pub trailing_syntax_parsed: bool,
    pub bits_consumed: usize,
}

impl PictureHeader {
    /// Parses the leading fields of `picture_header()` from a reader
    /// already positioned at its start.
    pub fn parse(r: &mut BitReader) -> Result<Self> {
        let pic_parameter_set_id = r.ue()?;
        Ok(PictureHeader {
            pic_parameter_set_id,
            trailing_syntax_parsed: false,
            bits_consumed: r.bit_pos(),
        })
    }

    pub fn parse_nal(nal: &[u8]) -> Result<Self> {
        let header = NalHeader::parse(nal)?;
        if header.nuh_unit_type != NAL_PH {
            return Err(crate::Error::InvalidParameterSet(
                "unexpected NAL unit type for picture header",
            ));
        }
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
    fn parses_ph_pic_parameter_set_id() {
        let mut w = BitWriter::new();
        w.ue(5);
        let mut nal = vec![0x00, 0x99]; // type 19 (PH), temporal 1
        nal.extend_from_slice(&w.finish_rbsp());
        let ph = PictureHeader::parse_nal(&nal).unwrap();
        assert_eq!(ph.pic_parameter_set_id, 5);
        assert!(!ph.trailing_syntax_parsed);
    }
}
