//! HEVC (H.265) adapter over `oc-hevc`.

use std::sync::Arc;

use oc_bitstream::nal::{split_annex_b, split_length_prefixed, split_sample, starts_annex_b};
use oc_hevc::decoder::Decoder;
use oc_hevc::nal::NalHeader;
use oc_hevc::{DecodedFrame, Stored};
use oc_media::{
    fourcc, Buffer, Chroma, Codec, Color, CodecInfo, Config, Decoder as FrameDecoder, Frame, FrameInfo,
    Plane, Samples,
};

/// The HEVC codec descriptor. The uid matches the DirectShow class id this
/// project has always registered, so upgrades keep working.
pub static HEVC: Hevc = Hevc;

static INFO: CodecInfo = CodecInfo {
    id: "hevc",
    name: "OC HEVC Decoder",
    uid: [
        0x7a, 0x1c, 0x5d, 0x0e, 0x9b, 0x2f, 0x4a, 0x63, 0xb1, 0xe8, 0x4f, 0x0d, 0x3c, 0x6a, 0x9b,
        0x21,
    ],
    fourccs: &[
        fourcc(b"HEVC"),
        fourcc(b"H265"),
        fourcc(b"HVC1"),
        fourcc(b"HEV1"),
        // MP4 sample entries are lowercase (`hvc1`/`hev1`) and the modern
        // Media Player queries CodecQuery with the exact subtype of the
        // sample entry.  Without these the app classifies the stream as
        // UnsupportedSubtype and offers the Store HEVC codec pack even
        // though this transform is registered and trusted.
        fourcc(b"hevc"),
        fourcc(b"h265"),
        fourcc(b"hvc1"),
        fourcc(b"hev1"),
    ],
    extensions: &[".hevc", ".h265", ".265"],
    preferred: true,
};

pub struct Hevc;

impl Codec for Hevc {
    fn info(&self) -> &'static CodecInfo {
        &INFO
    }

    fn create_with_threads(&self, threads: usize) -> Box<dyn FrameDecoder> {
        Box::new(HevcDecoder {
            decoder: Decoder::with_threads(threads),
        })
    }

    fn parse_config(&self, extradata: &[u8]) -> Result<Config, String> {
        if extradata.is_empty() {
            return Ok(config_of(4, Vec::new()));
        }
        if extradata[0] == 1 {
            let hvcc = oc_mp4::hvcc::HvcC::parse(extradata).map_err(|error| error.to_string())?;
            let mut parameter_sets = Vec::new();
            for nal_type in [32u8, 33, 34] {
                for nal in hvcc.nal_units(nal_type) {
                    parameter_sets.push(nal.to_vec());
                }
            }
            return Ok(config_of(1 + hvcc.length_size_minus_one as usize, parameter_sets));
        }
        if starts_annex_b(extradata) {
            let parameter_sets = split_annex_b(extradata)
                .into_iter()
                .filter(|nal| matches!(nal_type(nal), Some(32..=34)))
                .map(|nal| nal.to_vec())
                .collect();
            return Ok(config_of(4, parameter_sets));
        }
        Ok(config_of(4, Vec::new()))
    }

    fn split<'a>(&self, sample: &'a [u8], length_size: usize) -> Option<Vec<&'a [u8]>> {
        split_sample(sample, length_size, is_nal).or_else(|| {
            // No framing fits: keep what parses, up to the first bad length.
            let nals = split_length_prefixed(sample, length_size.clamp(1, 4));
            (!nals.is_empty()).then_some(nals)
        })
    }
}

/// A unit whose two byte header can be an HEVC one: forbidden_zero_bit clear
/// and nuh_temporal_id_plus1 not zero (7.4.2.2).
fn is_nal(unit: &[u8]) -> bool {
    unit.len() >= 2 && unit[0] & 0x80 == 0 && unit[1] & 0x07 != 0
}

struct HevcDecoder {
    decoder: Decoder,
}

impl FrameDecoder for HevcDecoder {
    fn decode(&mut self, nal: &[u8]) -> Result<Option<Frame>, String> {
        self.decoder
            .decode_frame(nal)
            .map(|frame| frame.map(frame_of))
            .map_err(|error| error.to_string())
    }

    fn flush(&mut self) -> Vec<Result<Frame, String>> {
        let mut rest = self.decoder.flush();
        std::iter::from_fn(|| rest.next_frame())
            .map(|frame| frame.map(frame_of).map_err(|error| error.to_string()))
            .collect()
    }
}

/// The samples of a frame where the decoder has them.
struct Shared(DecodedFrame);

impl Buffer for Shared {
    fn samples(&self, component: usize) -> Samples<'_> {
        match self.0.samples(component) {
            Stored::Bytes(samples) => Samples::Bytes(samples),
            Stored::Words(samples) => Samples::Words(samples),
        }
    }
}

fn frame_of(frame: DecodedFrame) -> Frame {
    let chroma = Chroma::from_idc(frame.chroma_format_idc());
    let (sub_w, sub_h) = chroma.subsampling();
    let [left, top, width, height] = frame.window();
    let window = |c: usize| match c {
        0 => [left, top, width, height],
        _ => [left / sub_w, top / sub_h, width.div_ceil(sub_w), height.div_ceil(sub_h)],
    };
    let has_chroma = chroma != Chroma::Monochrome;
    let ([primaries, transfer, matrix], full_range) = frame.color();
    let color = Color {
        primaries,
        transfer,
        matrix,
        full_range,
    };
    let [mut bit_depth, other] = frame.bit_depths();
    let [y, u, v] = if !has_chroma || bit_depth == other {
        let strides = [0, 1, 2].map(|c| frame.plane_size(c).0);
        let buffer: Arc<dyn Buffer> = Arc::new(Shared(frame));
        [0, 1, 2].map(|c| Plane::of(Arc::clone(&buffer), c, strides[c], window(c)))
    } else {
        // A frame has one depth, so this rare case takes a copy, in which the
        // window is at the origin.
        bit_depth = bit_depth.max(other);
        let mut picture = frame.into_picture();
        picture.equalize_depths();
        let own = |plane: oc_hevc::picture::Plane, c: usize| {
            let [_, _, width, height] = window(c);
            Plane::of(Arc::new(plane.data), 0, plane.width, [0, 0, width, height])
        };
        [own(picture.y, 0), own(picture.u, 1), own(picture.v, 2)]
    };
    Frame {
        info: FrameInfo {
            width,
            height,
            bit_depth: bit_depth as u8,
            chroma,
            color,
        },
        y,
        u: has_chroma.then_some(u),
        v: has_chroma.then_some(v),
    }
}

/// Build the codec configuration and pull the luma bit depth out of the SPS.
fn config_of(length_size: usize, parameter_sets: Vec<Vec<u8>>) -> Config {
    let bit_depth = parameter_sets.iter().find_map(|nal| {
        if nal_type(nal) == Some(33) {
            oc_hevc::param::Sps::parse_nal(nal)
                .ok()
                .map(|sps| sps.bit_depth_luma as u8)
        } else {
            None
        }
    });
    let display_size = parameter_sets.iter().find_map(|nal| {
        if nal_type(nal) == Some(33) {
            oc_hevc::param::Sps::parse_nal(nal)
                .ok()
                .map(|sps| {
                    let (width, height) = sps.crop_window();
                    (width, height)
                })
        } else {
            None
        }
    });
    Config {
        length_size,
        parameter_sets,
        bit_depth,
        display_size,
    }
}

fn nal_type(nal: &[u8]) -> Option<u8> {
    NalHeader::parse(nal).map(|header| header.nal_unit_type)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn length_prefixed(width: usize, nals: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for nal in nals {
            let length = nal.len();
            out.extend_from_slice(&(length as u32).to_be_bytes()[4 - width..]);
            out.extend_from_slice(nal);
        }
        out
    }

    /// A slice header: nal_unit_type 1, temporal id 1, and enough trailing bits
    /// for the header checks to accept it.
    const SLICE: [u8; 6] = [0x01, 0x01, 0xe0, 0x24, 0xfd, 0x7e];

    #[test]
    fn splits_a_length_prefixed_sample_at_every_width() {
        let sample = length_prefixed(4, &[&SLICE, &SLICE]);
        let nals = HEVC.split(&sample, 4).unwrap();
        assert_eq!(nals, vec![&SLICE[..], &SLICE[..]]);
        let sample = length_prefixed(2, &[&SLICE, &SLICE]);
        let nals = HEVC.split(&sample, 2).unwrap();
        assert_eq!(nals, vec![&SLICE[..], &SLICE[..]]);
    }

    #[test]
    fn a_length_that_looks_like_a_start_code_is_not_annex_b() {
        // 0x00000189 is both "00 00 01 89" and a four byte length, exactly the
        // ambiguity that made clips with a VPS first break.
        let mut sample = 0x189u32.to_be_bytes().to_vec();
        let mut unit = vec![0x01u8; 0x189];
        unit[1] = 0x01;
        sample.extend_from_slice(&unit);
        let nals = HEVC.split(&sample, 4).unwrap();
        assert_eq!(nals.len(), 1);
        assert_eq!(nals[0].len(), 0x189);
    }

    #[test]
    fn splits_an_annex_b_sample() {
        let mut sample = vec![0, 0, 0, 1];
        sample.extend_from_slice(&SLICE);
        sample.extend_from_slice(&[0, 0, 1]);
        sample.extend_from_slice(&SLICE);
        let nals = HEVC.split(&sample, 4).unwrap();
        assert_eq!(nals, vec![&SLICE[..], &SLICE[..]]);
    }

    #[test]
    fn garbage_has_no_framing() {
        assert!(HEVC.split(&[0xde, 0xad, 0xbe, 0xef, 0x00], 4).is_none());
    }

    fn hvcc(length_size_minus_one: u8) -> Vec<u8> {
        let record = oc_mp4::hvcc::HvcC {
            configuration_version: 1,
            general_profile_idc: 2,
            general_level_idc: 120,
            chroma_format: 1,
            bit_depth_luma_minus8: 2,
            bit_depth_chroma_minus8: 2,
            length_size_minus_one,
            arrays: vec![
                (32, true, vec![vec![0x40, 0x01, 0x0c]]),
                (33, true, vec![vec![0x42, 0x01, 0x01]]),
                (34, true, vec![vec![0x44, 0x01, 0xc0]]),
            ],
            ..Default::default()
        };
        record.to_bytes()
    }

    #[test]
    fn parses_an_hvcc_configuration_record() {
        let config = HEVC.parse_config(&hvcc(3)).unwrap();
        assert_eq!(config.length_size, 4);
        assert_eq!(config.parameter_sets.len(), 3);
        assert_eq!(config.parameter_sets[0], vec![0x40, 0x01, 0x0c]);
    }

    #[test]
    fn parses_annex_b_extradata() {
        let mut extradata = vec![0, 0, 0, 1];
        extradata.extend_from_slice(&[0x40, 0x01, 0x0c]);
        extradata.extend_from_slice(&[0, 0, 1]);
        extradata.extend_from_slice(&[0x42, 0x01, 0x01]);
        let config = HEVC.parse_config(&extradata).unwrap();
        assert_eq!(config.parameter_sets.len(), 2);
        assert_eq!(config.parameter_sets[1], vec![0x42, 0x01, 0x01]);
    }

    #[test]
    fn empty_extradata_is_in_band_streaming() {
        let config = HEVC.parse_config(&[]).unwrap();
        assert!(config.parameter_sets.is_empty());
        assert_eq!(config.length_size, 4);
    }
}
