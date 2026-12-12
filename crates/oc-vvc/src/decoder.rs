//! VVC decoder state: NAL dispatch over parameter sets, picture
//! headers and slice headers.
//!
//! Slice *data* decoding (CABAC entropy decoding, intra/inter
//! prediction, transforms, deblocking, SAO and ALF) is not
//! implemented yet. VCL NALs therefore fail with a named
//! `Error::Unsupported` after their slice-header prefix has been
//! parsed, rather than producing silently wrong pictures. No
//! `Picture` is ever returned until slice decoding lands.

use crate::error::{Error, Result};
use crate::nal::{self, NalHeader};
use crate::param::{Pps, Sps, Vps};
use crate::picture::PictureHeader;
use crate::slice::SliceHeader;

/// Picture parameters derived from the active SPS. No pixel data is
/// produced yet (see module docs); this exists so callers can ask
/// what a parameter set describes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub bit_depth_luma: u32,
    pub chroma_format_idc: u32,
}

#[derive(Debug, Default)]
pub struct Decoder {
    vps_list: Vec<Vps>,
    sps_list: Vec<Sps>,
    pps_list: Vec<Pps>,
    last_picture_header: Option<PictureHeader>,
    last_slice_header: Option<SliceHeader>,
}

impl Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn vps(&self) -> &[Vps] {
        &self.vps_list
    }

    pub fn sps(&self) -> &[Sps] {
        &self.sps_list
    }

    pub fn pps(&self) -> &[Pps] {
        &self.pps_list
    }

    pub fn last_picture_header(&self) -> Option<&PictureHeader> {
        self.last_picture_header.as_ref()
    }

    pub fn last_slice_header(&self) -> Option<&SliceHeader> {
        self.last_slice_header.as_ref()
    }

    /// Feeds one NAL unit (without start code / length prefix).
    /// Returns `Ok(None)` for every accepted non-picture NAL unit,
    /// and a named `Error::Unsupported` for VCL units (slice header
    /// prefix parsed, slice data not decoded).
    pub fn decode_nal(&mut self, nal: &[u8]) -> Result<Option<Picture>> {
        let header = NalHeader::parse(nal)?;
        let t = header.nuh_unit_type;
        match t {
            nal::NAL_VPS => {
                let vps = Vps::parse_nal(nal)?;
                self.vps_list.push(vps);
                Ok(None)
            }
            nal::NAL_SPS => {
                let sps = Sps::parse_nal(nal)?;
                self.sps_list.push(sps);
                Ok(None)
            }
            nal::NAL_PPS => {
                let pps = Pps::parse_nal(nal)?;
                self.pps_list.push(pps);
                Ok(None)
            }
            nal::NAL_PH => {
                let ph = PictureHeader::parse_nal(nal)?;
                self.last_picture_header = Some(ph);
                Ok(None)
            }
            nal::NAL_APS_PREFIX | nal::NAL_APS_SUFFIX => {
                // Adaptation parameter sets (ALF / LMCS / scaling)
                // are only consumed during slice decoding, which is
                // not implemented; accepting and ignoring them here
                // is safe because any following VCL unit is rejected.
                Ok(None)
            }
            nal::NAL_PREFIX_SEI
            | nal::NAL_SUFFIX_SEI
            | nal::NAL_AUD
            | nal::NAL_EOS
            | nal::NAL_EOB
            | nal::NAL_FD
            | nal::NAL_OPI => Ok(None),
            _ if nal::is_vcl(t) => {
                // Parse (and remember) the slice-header prefix, then
                // reject the slice data by name. If the header prefix
                // itself is truncated, that more specific error wins.
                let sh = SliceHeader::parse_nal(nal)?;
                self.last_slice_header = Some(sh);
                Err(Error::Unsupported(
                    "VVC CABAC slice data decoding (entropy, intra/inter prediction, transform, deblocking/SAO/ALF) not implemented",
                ))
            }
            _ => Err(Error::InvalidNalType(t)),
        }
    }

    /// No pictures are buffered yet (slice decoding not implemented).
    pub fn flush(&mut self) -> Vec<Picture> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitreader::BitWriter;

    fn sps_nal() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(0, 4);
        w.u(0, 3);
        w.u(1, 2);
        w.flag(false);
        w.ue(128);
        w.ue(128);
        w.flag(false); // conformance window
        w.flag(false); // flag after conformance window
        w.ue(2); // bit depth luma 10 (single depth element)
        w.ue(4); // log2_max_pic_order_cnt_lsb_minus4
        w.flag(true); // no_pic_partition
        w.flag(false);
        w.flag(false);
        let mut v = vec![0x00, 0x79];
        v.extend_from_slice(&w.finish_rbsp());
        v
    }

    fn pps_nal() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(0, 4);
        w.flag(false);
        let mut v = vec![0x00, 0x81];
        v.extend_from_slice(&w.finish_rbsp());
        v
    }

    #[test]
    fn accepts_parameter_sets_and_rejects_slice_data_by_name() {
        let mut d = Decoder::new();
        assert_eq!(d.decode_nal(&sps_nal()).unwrap(), None);
        assert_eq!(d.sps().len(), 1);
        assert_eq!(d.sps()[0].pic_width_in_luma_samples, 128);
        assert_eq!(d.decode_nal(&pps_nal()).unwrap(), None);
        assert_eq!(d.pps().len(), 1);

        // IDR slice NAL whose slice header starts with an inline
        // picture header (pps id 0) and first-slice flag.
        let mut w = BitWriter::new();
        w.flag(true);
        w.ue(0);
        w.flag(true);
        let mut slice = vec![0x00, 0x41];
        slice.extend_from_slice(&w.finish_rbsp());
        slice.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        let err = d.decode_nal(&slice).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(msg) if msg.contains("CABAC")),
            "expected named Unsupported for slice data, got {err:?}"
        );
        // The slice-header prefix was still recorded for probing.
        let sh = d.last_slice_header().expect("slice header prefix recorded");
        assert_eq!(sh.pic_parameter_set_id, Some(0));
        assert_eq!(sh.first_slice_segment_in_pic_flag, None);
        assert!(d.flush().is_empty());
    }

    #[test]
    fn accepts_sei_and_rejects_reserved_types() {
        let mut d = Decoder::new();
        // Suffix SEI header only (type 24, temporal 1).
        assert_eq!(d.decode_nal(&[0x00, 0xc1, 0x80]).unwrap(), None);
        // Reserved type 31.
        assert_eq!(
            d.decode_nal(&[0x00, 0xf9, 0x80]),
            Err(Error::InvalidNalType(31))
        );
        // Reserved VCL-range type 11 is not a defined VCL type.
        assert_eq!(
            d.decode_nal(&[0x00, 0x59, 0x80]),
            Err(Error::InvalidNalType(11))
        );
        // Garbage: forbidden_zero_bit set.
        assert!(d.decode_nal(&[0xff, 0xff]).is_err());
    }
}
