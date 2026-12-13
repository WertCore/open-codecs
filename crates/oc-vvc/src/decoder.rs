//! VVC decoder state: NAL dispatch over parameter sets, picture
//! headers and slice headers, picture tile-layout derivation, and
//! (from the CABAC slice-data stage) slice decoding to pictures.
//!
//! Slice *data* decoding lives in `crate::slice_data`; this module
//! owns the cross-NAL state and the feature gates that reject
//! unsupported features by name at the point they are signalled in
//! the slice header (inter slices, ALF/LMCS/SAO/deblocking/
//! dependent quantization, WPP, subpictures, LADF and persistent
//! Rice adaptation), rather than producing wrong pictures.

use crate::error::{Error, Result};
use crate::nal::{self, NalHeader};
use crate::param::{tile_boundaries, Pps, Sps, Vps};
use crate::picture::PictureHeader;
use crate::slice::{self, SliceHeader, SliceLayout};

/// Picture parameters derived from the active SPS/PPS. Pixel planes
/// are filled by slice decoding (`crate::slice_data`); see
/// `Picture::planes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub bit_depth_luma: u32,
    pub chroma_format_idc: u32,
    /// Decoded planes as (width, height, row-major samples) for
    /// components [Y, Cb, Cr] (chroma entries empty for monochrome).
    pub planes: Vec<(u32, u32, Vec<u16>)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PictureLayout {
    pub ctb_log2_size: u32,
    pub ctb_size: u32,
    pub pic_width_in_ctbs: u32,
    pub pic_height_in_ctbs: u32,
    pub tile_col_bounds_ctb: Vec<u32>,
    pub tile_row_bounds_ctb: Vec<u32>,
    pub num_tile_columns: u32,
    pub num_tile_rows: u32,
    pub num_tiles_in_pic: u32,
}

impl PictureLayout {
    pub fn new(sps: &Sps, pps: &Pps) -> Result<Self> {
        if let Some(pps_log2) = pps.log2_ctu_size_minus5 {
            if pps_log2 != sps.log2_ctu_size_minus5 {
                return Err(Error::InvalidParameterSet(
                    "pps_log2_ctu_size_minus5 != sps_log2_ctu_size_minus5",
                ));
            }
        }
        let ctb_log2_size = sps.ctb_log2_size();
        let ctb_size = sps.ctb_size();
        let pic_width_in_ctbs =
            (pps.pic_width_in_luma_samples + ctb_size - 1) / ctb_size;
        let pic_height_in_ctbs =
            (pps.pic_height_in_luma_samples + ctb_size - 1) / ctb_size;
        let (tile_col_bounds_ctb, tile_row_bounds_ctb) = if pps.no_pic_partition_flag {
            (
                vec![0, pic_width_in_ctbs],
                vec![0, pic_height_in_ctbs],
            )
        } else {
            (
                tile_boundaries(
                    pic_width_in_ctbs,
                    &pps.tile_column_width_minus1,
                    pps.num_exp_tile_columns_minus1,
                )?,
                tile_boundaries(
                    pic_height_in_ctbs,
                    &pps.tile_row_height_minus1,
                    pps.num_exp_tile_rows_minus1,
                )?,
            )
        };
        let num_tile_columns = (tile_col_bounds_ctb.len() - 1) as u32;
        let num_tile_rows = (tile_row_bounds_ctb.len() - 1) as u32;
        Ok(PictureLayout {
            ctb_log2_size,
            ctb_size,
            pic_width_in_ctbs,
            pic_height_in_ctbs,
            num_tile_columns,
            num_tile_rows,
            num_tiles_in_pic: num_tile_columns * num_tile_rows,
            tile_col_bounds_ctb,
            tile_row_bounds_ctb,
        })
    }

    pub fn slice_layout(&self) -> SliceLayout {
        SliceLayout {
            num_tiles_in_pic: self.num_tiles_in_pic,
            num_tile_columns: self.num_tile_columns,
            num_tile_rows: self.num_tile_rows,
        }
    }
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

    fn find_sps(&self, id: u8) -> Result<&Sps> {
        self.sps_list
            .iter()
            .rev()
            .find(|s| s.seq_parameter_set_id == id)
            .ok_or(Error::InvalidParameterSet("unknown SPS id"))
    }

    fn find_pps(&self, id: u32) -> Result<&Pps> {
        self.pps_list
            .iter()
            .rev()
            .find(|p| p.pic_parameter_set_id as u32 == id)
            .ok_or(Error::InvalidParameterSet("unknown PPS id"))
    }

    /// Feeds one NAL unit (without start code / length prefix).
    /// Returns `Ok(None)` for accepted non-picture NAL units and a
    /// named `Error::Unsupported` for VCL units whose signalled
    /// features are outside the implemented scope (until slice
    /// decoding lands, for all VCL units).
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
                let (pps_id, _) = PictureHeader::peek_pps_id(nal)?;
                let pps = self.find_pps(pps_id)?.clone();
                let sps = self.find_sps(pps.seq_parameter_set_id)?.clone();
                let ph = PictureHeader::parse_nal_with(nal, &sps, &pps)?;
                self.last_picture_header = Some(ph);
                Ok(None)
            }
            nal::NAL_APS_PREFIX | nal::NAL_APS_SUFFIX => {
                // APS payloads are only consumed by loop-filter /
                // scaling processes that are rejected by name when
                // signalled for a slice; accepting the NAL here is
                // safe because any following VCL unit passes the
                // feature gates in `decode_slice`.
                Ok(None)
            }
            nal::NAL_PREFIX_SEI
            | nal::NAL_SUFFIX_SEI
            | nal::NAL_AUD
            | nal::NAL_EOS
            | nal::NAL_EOB
            | nal::NAL_FD
            | nal::NAL_OPI
            | nal::NAL_DCI => Ok(None),
            _ if nal::is_vcl(t) => self.decode_slice(nal, &header),
            _ => Err(Error::InvalidNalType(t)),
        }
    }

    /// Parses the slice header, applies the feature gates in
    /// syntax order, and (once slice-data decoding is wired in)
    /// decodes the slice. Returns the completed picture for
    /// single-slice pictures.
    fn decode_slice(&mut self, nal: &[u8], header: &NalHeader) -> Result<Option<Picture>> {
        let inline_pps_id = slice::peek_inline_pps_id(nal)?;
        let pps_id = match inline_pps_id {
            Some(id) => id,
            None => match &self.last_picture_header {
                Some(ph) => ph.pic_parameter_set_id,
                None => {
                    return Err(Error::InvalidParameterSet(
                        "slice without picture header and no stored PH",
                    ))
                }
            },
        };
        let pps = self.find_pps(pps_id)?.clone();
        let sps = self.find_sps(pps.seq_parameter_set_id)?.clone();
        let layout = PictureLayout::new(&sps, &pps)?;
        let stored_ph = self.last_picture_header.clone();
        let (sh, inline_ph) = SliceHeader::parse_nal_with(
            nal,
            &sps,
            &pps,
            stored_ph.as_ref(),
            &layout.slice_layout(),
        )?;
        if let Some(ph) = inline_ph {
            self.last_picture_header = Some(ph);
        }
        self.last_slice_header = Some(sh.clone());
        // Feature gates in slice-header syntax order. The tile gate
        // comes first: multi-tile pictures need per-tile CABAC
        // resets/entry points (non-rect multi-tile already rejects
        // in the slice header at sh_slice_address; rect multi-tile
        // with single-slice-per-subpic reaches this gate).
        if layout.num_tiles_in_pic > 1 {
            return Err(Error::Unsupported(
                "multi-tile picture (num_tiles_in_pic > 1) not implemented",
            ));
        }
        if sh.slice_type != 2 {
            return Err(Error::Unsupported(
                "inter slice prediction (sh_slice_type P/B; CABAC inter decoding not implemented)",
            ));
        }
        if sps.subpic_info_present_flag {
            return Err(Error::Unsupported("subpicture partitioning"));
        }
        if sps.entropy_coding_sync_enabled_flag {
            return Err(Error::Unsupported(
                "WPP entropy-coding sync (sps_entropy_coding_sync_enabled_flag)",
            ));
        }
        if sps.persistent_rice_adaptation_enabled_flag {
            return Err(Error::Unsupported(
                "persistent Rice parameter adaptation (sps_persistent_rice_adaptation_enabled_flag)",
            ));
        }
        if sps.ladf_enabled_flag {
            return Err(Error::Unsupported(
                "LADF luma adaptive quantization (sps_ladf_enabled_flag)",
            ));
        }
        if sh.alf_enabled_flag || sh.alf_cc_cb_enabled_flag || sh.alf_cc_cr_enabled_flag {
            return Err(Error::Unsupported(
                "ALF loop filter (sh_alf_enabled_flag)",
            ));
        }
        if sh.lmcs_used_flag {
            return Err(Error::Unsupported("LMCS luma mapping (sh_lmcs_used_flag)"));
        }
        if sh.explicit_scaling_list_used_flag {
            return Err(Error::Unsupported(
                "explicit scaling lists (sh_explicit_scaling_list_used_flag)",
            ));
        }
        if sh.sao_luma_used_flag || sh.sao_chroma_used_flag {
            return Err(Error::Unsupported(
                "SAO loop filter (sh_sao_*_used_flag)",
            ));
        }
        if !sh.deblocking_filter_disabled_flag {
            return Err(Error::Unsupported(
                "deblocking filter enabled for slice (loop filtering not implemented)",
            ));
        }
        if sh.dep_quant_used_flag {
            return Err(Error::Unsupported(
                "dependent quantization (sh_dep_quant_used_flag)",
            ));
        }
        let _ = header;
        self.decode_slice_data(nal, &sps, &pps, &sh, &layout)
    }

    fn decode_slice_data(
        &mut self,
        nal: &[u8],
        sps: &Sps,
        pps: &Pps,
        sh: &SliceHeader,
        layout: &PictureLayout,
    ) -> Result<Option<Picture>> {
        let rbsp = crate::bitreader::ebsp_to_rbsp(&nal[2..]);
        let header_bits = sh.bits_consumed;
        let cabac_start = header_bits / 8;
        if cabac_start > rbsp.len() {
            return Err(Error::UnexpectedEof);
        }
        let ph = match &self.last_picture_header {
            Some(ph) => ph,
            None => {
                return Err(Error::InvalidParameterSet(
                    "slice without picture header",
                ))
            }
        };
        let mut dec = crate::slice_data::SliceDecoder::new(
            sps,
            pps,
            ph,
            sh,
            layout,
            &rbsp[cabac_start..],
        )?;
        let picture = dec.decode_picture()?;
        Ok(Some(picture))
    }

    /// Pictures are returned directly from `decode_nal` when their
    /// (single) slice completes, so nothing is buffered here.
    pub fn flush(&mut self) -> Vec<Picture> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitreader::BitWriter;

    fn sps_nal() -> Vec<u8> {
        sps_nal_wh(128, 128)
    }

    fn sps_nal_wh(pic_w: u32, pic_h: u32) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(0, 4);
        w.u(1, 3);
        w.u(1, 2);
        w.u(2, 2);
        w.flag(false); // no ptl
        w.flag(false);
        w.flag(false); // gdr, resampling
        w.ue(pic_w);
        w.ue(pic_h);
        w.flag(false); // conformance
        w.flag(false); // subpic info
        w.ue(2); // bitdepth 10
        w.flag(false); // entropy sync
        w.flag(false); // entry points
        w.u(4, 4); // log2 poc lsb -4
        w.flag(false); // poc msb cycle
        w.u(0, 2);
        w.u(0, 2); // extra bytes
        w.ue(0);
        w.flag(false); // partition override enabled
        w.ue(1);
        w.ue(3);
        w.ue(2);
        w.ue(2); // intra luma
        w.flag(true); // dual tree
        w.ue(1);
        w.ue(3);
        w.ue(3);
        w.ue(2); // chroma intra
        w.ue(1);
        w.ue(3);
        w.ue(4);
        w.ue(3); // inter
        w.flag(true); // max luma transform 64
        w.flag(false); // transform skip
        w.flag(false); // mts
        w.flag(false); // lfnst
        w.flag(false); // joint cbcr
        w.flag(true); // same qp table
        w.se(0);
        w.ue(0);
        w.ue(0);
        w.ue(0); // qp table with one point
        w.flag(false); // sao
        w.flag(false); // alf
        w.flag(false); // lmcs
        w.flag(false);
        w.flag(false); // weighted
        w.flag(false); // long term
        w.flag(false); // idr rpl
        w.flag(false); // rpl1 same
        w.ue(0);
        w.ue(0); // ref lists
        w.flag(false); // wraparound
        w.flag(false); // temporal mvp
        w.flag(false); // amvr
        w.flag(false); // bdof
        w.flag(false); // smvd
        w.flag(false); // dmvr
        w.flag(false); // mmvd
        w.ue(0); // six minus merge
        w.flag(false); // sbt
        w.flag(false); // affine
        w.flag(false); // bcw
        w.flag(false); // ciip
        w.flag(false); // gpm
        w.ue(0); // parallel merge
        w.flag(false); // isp
        w.flag(false); // mrl
        w.flag(false); // mip
        w.flag(false); // cclm
        w.flag(false);
        w.flag(false); // chroma colloc
        w.flag(false); // palette
        w.flag(false); // ibc
        w.flag(false); // ladf
        w.flag(false); // explicit scaling
        w.flag(false); // dep quant
        w.flag(false); // sign hiding
        w.flag(false); // virtual boundaries
        w.flag(false); // field seq
        w.flag(false); // vui
        w.flag(false); // extension
        let mut v = vec![0x00, 0x79];
        v.extend_from_slice(&w.finish_rbsp());
        v
    }

    fn pps_nal() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(0, 6);
        w.u(0, 4);
        w.flag(false);
        w.ue(128);
        w.ue(128);
        w.flag(false);
        w.flag(false);
        w.flag(false);
        w.flag(true); // no pic partition
        w.flag(false); // subpic mapping
        w.flag(false); // cabac init
        w.ue(0);
        w.ue(0);
        w.flag(false);
        w.flag(false);
        w.flag(false);
        w.flag(false);
        w.se(0);
        w.flag(false); // cu qp delta
        w.flag(false); // chroma tool offsets
        w.flag(true); // deblocking control present
        w.flag(false); // override
        w.flag(true); // disabled
        w.flag(false);
        w.flag(false);
        w.flag(false);
        let mut v = vec![0x00, 0x81];
        v.extend_from_slice(&w.finish_rbsp());
        v
    }

    #[test]
    fn accepts_parameter_sets_and_rejects_garbage_slice_data() {
        let mut d = Decoder::new();
        assert_eq!(d.decode_nal(&sps_nal()).unwrap(), None);
        assert_eq!(d.sps().len(), 1);
        assert_eq!(d.sps()[0].pic_width_max_in_luma_samples, 128);
        assert_eq!(d.decode_nal(&pps_nal()).unwrap(), None);
        assert_eq!(d.pps().len(), 1);

        // IDR slice with inline PH (pps 0, poc 0), intra slice type
        // inferred (inter not allowed), qp_delta 0, ts disabled
        // inferred (transform skip disabled in SPS above).
        let mut w = BitWriter::new();
        w.flag(true); // ph in slice
        w.flag(true); // gdr_or_irap
        w.flag(false); // non_ref
        w.flag(false); // gdr_pic
        w.flag(false); // inter allowed
        w.ue(0); // pps id
        w.u(0, 8); // poc lsb (log2 = 4+4)
        w.flag(false); // no_output_of_prior_pics
        w.se(0); // qp delta
        // byte alignment: 1 + zeros to byte
        w.flag(true);
        while w.bit_len() % 8 != 0 {
            w.flag(false);
        }
        let mut slice = vec![0x00, 0x41];
        slice.extend_from_slice(&w.finish_rbsp());
        slice.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        // Garbage CABAC bytes must fail cleanly (EOF/decode error),
        // never panic or silently produce a picture.
        let err = d.decode_nal(&slice).unwrap_err();
        assert!(
            matches!(
                err,
                Error::UnexpectedEof | Error::Decode(_) | Error::Unsupported(_)
            ),
            "expected clean decode failure for garbage slice data, got {err:?}"
        );
        let sh = d.last_slice_header().expect("slice header recorded");
        assert_eq!(sh.pic_parameter_set_id, 0);
        assert_eq!(sh.slice_type, 2);
        assert!(d.flush().is_empty());
    }

    fn pps_tiles_rect_nal() -> Vec<u8> {
        // 256x128, CTU 128, two tile columns (explicit widths 1,1
        // CTBs), one tile row, rect_slice + single-slice-per-subpic.
        let mut w = BitWriter::new();
        w.u(0, 6);
        w.u(0, 4);
        w.flag(false); // mixed nalu
        w.ue(256);
        w.ue(128);
        w.flag(false); // conformance
        w.flag(false); // scaling window
        w.flag(false); // output flag present
        w.flag(false); // no pic partition = 0
        w.flag(false); // subpic mapping
        w.u(2, 2); // pps log2 ctu minus5 = 2 (== SPS)
        w.ue(1); // num_exp_tile_columns_minus1
        w.ue(0); // num_exp_tile_rows_minus1
        w.ue(0);
        w.ue(0); // tile column widths (1 CTB each)
        w.ue(0); // tile row height (1 CTB uniform)
        w.flag(true); // loop filter across tiles
        w.flag(true); // rect_slice_flag
        w.flag(true); // single_slice_per_subpic_flag
        w.flag(true); // loop filter across slices
        w.flag(false); // cabac init present
        w.ue(0);
        w.ue(0);
        w.flag(false); // rpl1 idx
        w.flag(false); // weighted pred
        w.flag(false); // weighted bipred
        w.flag(false); // wraparound
        w.se(0); // init qp
        w.flag(false); // cu qp delta
        w.flag(false); // chroma tool offsets
        w.flag(true); // deblocking control present
        w.flag(false); // override
        w.flag(true); // disabled
        w.flag(false); // rpl_info_in_ph
        w.flag(false); // sao_info_in_ph
        w.flag(false); // alf_info_in_ph
        w.flag(false); // qp_delta_info_in_ph
        w.flag(false); // ph extension
        w.flag(false); // sh extension
        w.flag(false); // extension
        let mut v = vec![0x00, 0x81];
        v.extend_from_slice(&w.finish_rbsp());
        v
    }

    #[test]
    fn rect_multi_tile_picture_rejected_by_name() {
        let mut d = Decoder::new();
        assert_eq!(d.decode_nal(&sps_nal_wh(256, 128)).unwrap(), None);
        assert_eq!(d.decode_nal(&pps_tiles_rect_nal()).unwrap(), None);
        // IDR slice with inline PH, intra, qp_delta 0 (same shape
        // as accepts_parameter_sets_and_rejects_garbage_slice_data).
        let mut w = BitWriter::new();
        w.flag(true);
        w.flag(true);
        w.flag(false);
        w.flag(false);
        w.flag(false);
        w.ue(0);
        w.u(0, 8);
        w.flag(false); // no_output_of_prior_pics
        w.se(0); // qp delta
        w.flag(true);
        while w.bit_len() % 8 != 0 {
            w.flag(false);
        }
        let mut slice = vec![0x00, 0x41];
        slice.extend_from_slice(&w.finish_rbsp());
        slice.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        let err = d.decode_nal(&slice).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(msg) if msg.contains("multi-tile")),
            "expected named multi-tile Unsupported, got {err:?}"
        );
    }

    #[test]
    fn accepts_sei_and_rejects_reserved_types() {
        let mut d = Decoder::new();
        assert_eq!(d.decode_nal(&[0x00, 0xc1, 0x80]).unwrap(), None);
        assert_eq!(
            d.decode_nal(&[0x00, 0xf9, 0x80]),
            Err(Error::InvalidNalType(31))
        );
        assert_eq!(
            d.decode_nal(&[0x00, 0x59, 0x80]),
            Err(Error::InvalidNalType(11))
        );
        assert!(d.decode_nal(&[0xff, 0xff]).is_err());
    }
}
