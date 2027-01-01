//! Pictures for a place in a stream that another encoder made.
//!
//! They use the sequence parameter set that is there, so that pictures that
//! follow can refer to them, and a picture parameter set of their own. When they
//! are coded without loss, a decoder has the same samples as before, and what
//! follows stays as it is, to the bit (H.265 7.3.8.5, `cu_transquant_bypass_flag`).

use oc_bitstream::BitWriter;
use oc_hevc::param::Sps;

use crate::video::{nal, write_slice, Engine, Layout, Planes};
use crate::{Error, Result};

/// The place of a picture in the stream.
#[derive(Clone, Copy, Debug)]
pub struct Place<'a> {
    /// 21 for the first one of a stream, and that of the picture whose place it
    /// takes for any other.
    pub nal_type: u8,
    pub temporal_id: u8,
    /// Picture order count.
    pub poc: i32,
    /// Those of earlier pictures that must be kept, for this one or later ones.
    pub keep: &'a [i32],
    /// Whether the picture that was coded before by the same encoder may be
    /// predicted from. It has to be in `keep`.
    pub predict: bool,
}

pub struct SpliceEncoder {
    engine: Engine,
    sps: Sps,
    pps_id: u32,
    qp: i32,
    /// Order count of the picture before.
    before: Option<i32>,
}

/// Samples of all planes, without gaps between rows and in the size of the
/// sequence parameter set, not only the part to display.
#[derive(Clone, Copy)]
pub enum Samples<'a> {
    Bytes([&'a [u8]; 3]),
    Words([&'a [u16]; 3]),
}

impl SpliceEncoder {
    /// For the stream of `sps`. `pps_id` is a number that it does not use. Without
    /// a `qp`, pictures are coded without loss. Fails for streams with tools that
    /// this encoder does not have.
    pub fn new(sps: &Sps, pps_id: u32, qp: Option<i32>, threads: usize) -> Result<SpliceEncoder> {
        let (min_cb, ctb) = (1usize << sps.log2_min_cb.min(9), 1usize << sps.log2_ctb.min(9));
        let (width, height) = (sps.width as usize, sps.height as usize);
        let sizes = min_cb <= 16
            && (16..=64).contains(&ctb)
            && min_cb <= ctb
            && width % min_cb == 0
            && height % min_cb == 0
            && (8..=8192).contains(&width)
            && (8..=8192).contains(&height);
        let transforms = (16..=32).contains(&(sps.max_tb_size() as usize)) && sps.log2_min_tb < sps.log2_min_cb;
        if !sizes || !transforms || sps.log2_min_tb > 3 {
            return Err(Error::InvalidSize);
        }
        let plain = sps.chroma_format_idc == 1
            && !sps.separate_colour_plane
            && sps.bit_depth_luma == sps.bit_depth_chroma
            && !sps.uses_range_extensions()
            && !(sps.implicit_rdpcm || sps.explicit_rdpcm || sps.transform_skip_rotation || sps.transform_skip_context)
            && !(sps.persistent_rice || sps.cabac_bypass_alignment || sps.intra_smoothing_disabled || sps.extended_precision);
        if !plain || pps_id > 63 || !(4..=16).contains(&sps.log2_max_poc_lsb) {
            return Err(Error::InvalidDepth);
        }
        let layout = Layout {
            ctb,
            min_cb,
            min_tb: 1 << sps.log2_min_tb,
            max_tb: sps.max_tb_size() as usize,
            intra_splits: sps.max_transform_hierarchy_depth_intra,
            inter_split: sps.max_transform_hierarchy_depth_inter > 0,
            pcm: sps.pcm_enabled.then(|| {
                let min = 1usize << sps.log2_min_pcm_cb.min(9);
                (min, min << sps.log2_diff_max_min_pcm_cb.min(9))
            }),
            strong_smoothing: sps.strong_intra_smoothing,
            lossless: qp.is_none(),
        };
        Ok(SpliceEncoder {
            engine: Engine::new(width, height, sps.bit_depth_luma, layout, threads)?,
            sps: sps.clone(),
            pps_id,
            qp: qp.unwrap_or(26).clamp(0, 50),
            before: None,
        })
    }

    /// The picture parameter set to add to the stream.
    pub fn parameter_set(&self) -> Vec<u8> {
        let lossless = self.engine.layout.lossless;
        let mut w = BitWriter::new();
        w.ue(self.pps_id);
        w.ue(self.sps.id);
        w.flag(false); // dependent_slice_segments_enabled_flag
        w.flag(false); // output_flag_present_flag
        w.u(0, 3); // num_extra_slice_header_bits
        w.flag(false); // sign_data_hiding_enabled_flag
        w.flag(false); // cabac_init_present_flag
        w.ue(0); // num_ref_idx_l0_default_active_minus1
        w.ue(0); // num_ref_idx_l1_default_active_minus1
        w.se(self.qp - 26); // init_qp_minus26
        w.flag(false); // constrained_intra_pred_flag
        w.flag(false); // transform_skip_enabled_flag
        w.flag(false); // cu_qp_delta_enabled_flag
        w.se(0); // pps_cb_qp_offset
        w.se(0); // pps_cr_qp_offset
        w.flag(false); // pps_slice_chroma_qp_offsets_present_flag
        w.flag(false); // weighted_pred_flag
        w.flag(false); // weighted_bipred_flag
        w.flag(lossless); // transquant_bypass_enabled_flag
        w.flag(false); // tiles_enabled_flag
        w.flag(true); // entropy_coding_sync_enabled_flag
        w.flag(false); // pps_loop_filter_across_slices_enabled_flag
        w.flag(lossless); // deblocking_filter_control_present_flag
        if lossless {
            w.flag(false); // deblocking_filter_override_enabled_flag
            w.flag(true); // pps_deblocking_filter_disabled_flag
        }
        // The lists of the sequence, if it has any, stay without effect.
        w.flag(false); // pps_scaling_list_data_present_flag
        w.flag(false); // lists_modification_present_flag
        w.ue(0); // log2_parallel_merge_level_minus2
        w.flag(false); // slice_segment_header_extension_present_flag
        w.flag(false); // pps_extension_present_flag
        nal(34, w)
    }

    /// Codes a picture as one NAL unit.
    pub fn encode(&mut self, samples: Samples, place: Place) -> Result<Vec<u8>> {
        let (w, h) = (self.sps.width as usize, self.sps.height as usize);
        let sizes = [w * h, w * h / 4, w * h / 4];
        match (&mut self.engine.planes, samples) {
            (Planes::Eight(planes), Samples::Bytes(from)) if (0..3).all(|c| from[c].len() >= sizes[c]) => {
                planes.load(from, w, h)
            }
            (Planes::Ten(planes), Samples::Words(from)) if (0..3).all(|c| from[c].len() >= sizes[c]) => {
                planes.load(from, w, h)
            }
            (Planes::Eight(_), Samples::Bytes(_)) | (Planes::Ten(_), Samples::Words(_)) => {
                return Err(Error::InputTooShort)
            }
            _ => return Err(Error::InvalidDepth),
        }
        let before = self.before.filter(|poc| place.predict && place.keep.contains(poc));
        self.before = Some(place.poc);
        let rows = self.engine.code(before.is_some(), self.qp);
        let mut header = self.header(place, before);
        header.ue(0); // slice_qp_delta is zero
        let mut nal = write_slice(place.nal_type, header, &rows);
        nal[1] = place.temporal_id + 1;
        Ok(nal)
    }

    /// The slice header up to `slice_qp_delta` (7.3.6.1).
    fn header(&self, place: Place, before: Option<i32>) -> BitWriter {
        let sps = &self.sps;
        let mut w = BitWriter::new();
        w.flag(true); // first_slice_segment_in_pic_flag
        if (16..=23).contains(&place.nal_type) {
            w.flag(false); // no_output_of_prior_pics_flag
        }
        w.ue(self.pps_id);
        w.ue(if before.is_some() { 1 } else { 2 }); // slice_type
        let bits = sps.log2_max_poc_lsb;
        w.u(place.poc as u32 & ((1 << bits) - 1), bits);
        w.flag(false); // short_term_ref_pic_set_sps_flag
        if sps.num_short_term_ref_pic_sets > 0 {
            w.flag(false); // inter_ref_pic_set_prediction_flag
        }
        let mut earlier: Vec<i32> = place.keep.iter().copied().filter(|&poc| poc < place.poc).collect();
        let mut later: Vec<i32> = place.keep.iter().copied().filter(|&poc| poc > place.poc).collect();
        earlier.sort_unstable_by(|a, b| b.cmp(a));
        later.sort_unstable();
        earlier.dedup();
        later.dedup();
        w.ue(earlier.len() as u32);
        w.ue(later.len() as u32);
        for side in [&earlier, &later] {
            let mut last = place.poc;
            for &poc in side {
                w.ue(poc.abs_diff(last) - 1); // delta_poc_minus1
                w.flag(before == Some(poc)); // used_by_curr_pic_flag
                last = poc;
            }
        }
        if sps.long_term_ref_pics_present {
            if sps.num_long_term_ref_pics_sps > 0 {
                w.ue(0); // num_long_term_sps
            }
            w.ue(0); // num_long_term_pics
        }
        if sps.temporal_mvp_enabled {
            // Allows later pictures to look at the motion before this one, which
            // has no meaning for intra prediction.
            w.flag(before.is_none()); // slice_temporal_mvp_enabled_flag
        }
        if sps.sao_enabled {
            w.u(0, 2); // for luma and chroma
        }
        if before.is_some() {
            w.flag(false); // num_ref_idx_active_override_flag
            w.ue(3); // five_minus_max_num_merge_cand: 2
        }
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sequence parameter set with tools that [`crate::VideoEncoder`] does not
    /// use.
    #[derive(Clone, Copy, Debug)]
    struct Shape {
        size: (u32, u32),
        ten: bool,
        /// Logarithms of the smallest coding block, the tree block, and the
        /// smallest and largest transform block.
        logs: [u32; 4],
        depths: [u32; 2],
        pcm: bool,
        other: bool,
    }

    fn sps(shape: Shape) -> (Vec<u8>, Vec<u8>) {
        let profile = |w: &mut BitWriter| {
            w.u(2, 8);
            w.u(0x2000_0000, 32);
            w.u(0b1011, 4);
            w.u(0, 32);
            w.u(0, 12);
            w.u(123, 8);
        };
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(3, 2);
        w.u(0, 6);
        w.u(0, 3);
        w.flag(true);
        w.u(0xffff, 16);
        profile(&mut w);
        w.flag(false);
        w.ue(4);
        w.ue(0);
        w.ue(0);
        w.u(0, 6);
        w.ue(0);
        w.u(0, 2);
        let vps = nal(32, w);
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(0, 3);
        w.flag(true);
        profile(&mut w);
        w.ue(3);
        w.ue(1);
        w.ue(shape.size.0);
        w.ue(shape.size.1);
        w.flag(false);
        w.ue(shape.ten as u32 * 2);
        w.ue(shape.ten as u32 * 2);
        w.ue(4);
        w.flag(false);
        w.ue(4);
        w.ue(0);
        w.ue(0);
        let [cb, ctb, tb, max_tb] = shape.logs;
        w.ue(cb - 3);
        w.ue(ctb - cb);
        w.ue(tb - 2);
        w.ue(max_tb - tb);
        w.ue(shape.depths[0]);
        w.ue(shape.depths[1]);
        w.flag(false); // scaling lists
        w.flag(shape.other); // asymmetric partitions
        w.flag(shape.other); // sample adaptive offset
        w.flag(shape.pcm);
        if shape.pcm {
            w.u(7, 4);
            w.u(7, 4);
            w.ue(0);
            w.ue(ctb.min(5) - 3);
            w.flag(false);
        }
        w.ue(shape.other as u32); // sets of reference pictures
        if shape.other {
            w.ue(1);
            w.ue(0);
            w.ue(0);
            w.flag(true);
        }
        w.flag(shape.other); // long-term pictures
        if shape.other {
            w.ue(0);
        }
        w.flag(shape.other); // temporal vectors
        w.flag(shape.other); // strong smoothing
        w.flag(false);
        w.flag(false);
        (vps, nal(33, w))
    }

    fn picture(shape: Shape, t: usize) -> [Vec<u16>; 3] {
        let scale = if shape.ten { 4.0 } else { 1.0 };
        let mut state = 77 + t as u32;
        [0, 1, 1].map(|sub| {
            let (w, h) = (shape.size.0 as usize >> sub, shape.size.1 as usize >> sub);
            (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w + 2 * t) as f64, (i / w + t) as f64);
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    // Slopes, still parts, texture, and noise in a corner.
                    let noise = if x > y * 2.0 { (state >> 27) as f64 } else { 0.0 };
                    let texture = if (i / w) % 64 < 32 { 40.0 * (x / 5.0).sin() * (y / 7.0).cos() } else { 0.0 };
                    ((90.0 + x * 0.2 + y * 0.1 + texture + noise) * scale) as u16
                })
                .collect()
        })
    }

    fn check(shape: Shape, qp: Option<i32>) -> usize {
        let (vps, sps) = sps(shape);
        let parsed = Sps::parse_nal(&sps).unwrap();
        let mut encoder = SpliceEncoder::new(&parsed, 5, qp, 0).unwrap();
        let mut units = vec![vps, sps, encoder.parameter_set()];
        let pictures: Vec<_> = (0..5).map(|t| picture(shape, t)).collect();
        for (t, planes) in pictures.iter().enumerate() {
            // Order counts that go around.
            let poc = 254 + t as i32;
            let keep = [poc - 2, poc - 1];
            let place = Place {
                nal_type: if t == 0 { 21 } else { 1 },
                temporal_id: 0,
                poc,
                keep: &keep[2 - t.min(2)..],
                predict: t != 3,
            };
            let bytes: Vec<Vec<u8>> = planes.iter().map(|p| p.iter().map(|&v| v as u8).collect()).collect();
            let samples = match shape.ten {
                true => Samples::Words([&planes[0], &planes[1], &planes[2]]),
                false => Samples::Bytes([&bytes[0], &bytes[1], &bytes[2]]),
            };
            units.push(encoder.encode(samples, place).unwrap());
        }
        let size = units.iter().map(Vec::len).sum();
        let mut decoder = oc_hevc::Decoder::new();
        let units: Vec<&[u8]> = units.iter().map(|unit| &unit[..]).collect();
        let decoded = decoder.decode_nals(&units).unwrap_or_else(|error| panic!("{shape:?} {qp:?}: {error}"));
        assert_eq!(decoded.len(), 5, "{shape:?}");
        for (t, (made, planes)) in decoded.iter().zip(&pictures).enumerate() {
            for (c, (made, planes)) in [&made.y, &made.u, &made.v].into_iter().zip(planes).enumerate() {
                if qp.is_none() {
                    let wrong = made.data.iter().zip(planes).position(|(a, b)| a != b);
                    assert_eq!(wrong.map(|at| (at % made.width, at / made.width)), None, "{shape:?} {t} {c}");
                } else {
                    let off: u64 = made.data.iter().zip(planes).map(|(a, b)| a.abs_diff(*b) as u64).sum();
                    assert!(off < if shape.ten { 40 } else { 12 } * planes.len() as u64, "{shape:?} {t} {c}");
                }
            }
        }
        size
    }

    #[test]
    fn pictures_fit_into_streams_of_every_shape() {
        let base = Shape { size: (208, 136), ten: false, logs: [3, 5, 2, 5], depths: [0, 0], pcm: false, other: false };
        let shapes = [
            base,
            Shape { logs: [3, 6, 2, 5], depths: [1, 1], other: true, ..base },
            Shape { logs: [3, 4, 2, 4], depths: [2, 2], pcm: true, ..base },
            Shape { logs: [4, 6, 3, 5], size: (208, 144), ten: true, pcm: true, other: true, ..base },
            Shape { logs: [3, 5, 2, 4], ten: true, depths: [2, 0], other: true, ..base },
            Shape { logs: [3, 6, 2, 5], size: (8, 8), other: true, ..base },
            Shape { logs: [3, 6, 2, 5], size: (72, 264), ten: true, pcm: true, ..base },
        ];
        for shape in shapes {
            let exact = check(shape, None);
            let small = check(shape, Some(30));
            assert!(small < exact, "{shape:?}: {small} {exact}");
        }
    }

    #[test]
    fn other_streams_are_refused() {
        let base = Shape { size: (64, 64), ten: false, logs: [3, 5, 2, 5], depths: [0, 0], pcm: false, other: false };
        let parse = |shape| Sps::parse_nal(&sps(shape).1).unwrap();
        assert!(SpliceEncoder::new(&parse(base), 64, None, 1).is_err());
        assert!(SpliceEncoder::new(&parse(Shape { logs: [5, 6, 2, 5], ..base }), 1, None, 1).is_err());
        assert!(SpliceEncoder::new(&Sps { chroma_format_idc: 2, ..parse(base) }, 1, None, 1).is_err());
        assert!(SpliceEncoder::new(&Sps { bit_depth_luma: 12, bit_depth_chroma: 12, ..parse(base) }, 1, None, 1).is_err());
        assert!(SpliceEncoder::new(&Sps { implicit_rdpcm: true, ..parse(base) }, 1, None, 1).is_err());
        assert!(SpliceEncoder::new(&Sps::default(), 1, None, 1).is_err());
    }
}
