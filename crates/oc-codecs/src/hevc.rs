//! HEVC (H.265) adapter over `oc-hevc`.

use oc_hevc::decoder::Decoder;
use oc_hevc::nal::{split_annex_b, NalHeader};
use oc_hevc::picture::Picture;
use oc_media::{fourcc, Chroma, Codec, CodecInfo, Config, Decoder as FrameDecoder, Frame, FrameInfo, Plane};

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

    fn create(&self) -> Box<dyn FrameDecoder> {
        Box::new(HevcDecoder {
            decoder: Decoder::new(),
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
        // A sample may be length prefixed (hvcC) or Annex B, and a four byte
        // length such as 00 00 01 89 looks exactly like a start code, so the
        // width walks get the first try and Annex B only when none fits.
        let mut tried = [false; 5];
        for width in [length_size, 4, 2, 1] {
            if width == 0 || width > 4 || tried[width] {
                continue;
            }
            tried[width] = true;
            if let Some(nals) = walk_nals(sample, width) {
                return Some(nals);
            }
        }
        if starts_annex_b(sample) {
            let nals = split_annex_b(sample);
            if !nals.is_empty() {
                return Some(nals);
            }
        }
        walk_prefixes(sample, length_size)
    }
}

struct HevcDecoder {
    decoder: Decoder,
}

impl FrameDecoder for HevcDecoder {
    fn decode(&mut self, nal: &[u8]) -> Result<Option<Frame>, String> {
        self.decoder
            .decode_nal(nal)
            .map(|picture| picture.map(frame_of))
            .map_err(|error| error.to_string())
    }

    fn flush(&mut self) -> Vec<Frame> {
        // The errors are not lost: this decoder has no threads of its own, so
        // `decode` already returned them.
        self.decoder.flush().into_iter().flatten().map(frame_of).collect()
    }
}

/// Move the decoder's planes into the neutral frame; no pixel is copied here.
fn frame_of(mut picture: Picture) -> Frame {
    picture.equalize_depths();
    let Picture {
        visible_width,
        visible_height,
        width,
        height,
        bit_depth,
        chroma_format_idc,
        y,
        u,
        v,
        ..
    } = picture;
    let chroma = Chroma::from_idc(chroma_format_idc);
    let info = FrameInfo {
        width: if visible_width == 0 { width } else { visible_width },
        height: if visible_height == 0 { height } else { visible_height },
        bit_depth: bit_depth as u8,
        chroma,
    };
    let plane = |source: oc_hevc::picture::Plane| Plane {
        stride: source.width,
        height: source.height,
        data: source.data,
    };
    let (u, v) = match chroma {
        Chroma::Monochrome => (None, None),
        _ => (Some(plane(u)), Some(plane(v))),
    };
    Frame {
        info,
        y: plane(y),
        u,
        v,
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

fn starts_annex_b(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

fn nal_type(nal: &[u8]) -> Option<u8> {
    NalHeader::parse(nal).map(|header| header.nal_unit_type)
}

/// Every NAL unit of `data`, or `None` when `width` does not fit the sample.
fn walk_nals(data: &[u8], width: usize) -> Option<Vec<&[u8]>> {
    let mut out = Vec::new();
    let mut index = 0;
    while index < data.len() {
        if index + width > data.len() {
            return None;
        }
        let mut length = 0usize;
        for offset in 0..width {
            length = (length << 8) | data[index + offset] as usize;
        }
        index += width;
        if length == 0 || index + length > data.len() {
            return None;
        }
        let nal = &data[index..index + length];
        // Reject lengths that cannot be NAL units: a forbidden zero bit or a
        // zero temporal id means the width guess is wrong.
        if length < 2 || nal[0] & 0x80 != 0 || nal[1] & 0x07 == 0 {
            return None;
        }
        out.push(nal);
        index += length;
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// The tolerant walk used when no width fits: keep what parses, stop at the
/// first length that runs past the end.
fn walk_prefixes(data: &[u8], width: usize) -> Option<Vec<&[u8]>> {
    let width = width.clamp(1, 4);
    let mut out = Vec::new();
    let mut index = 0;
    while index + width <= data.len() {
        let mut length = 0usize;
        for offset in 0..width {
            length = (length << 8) | data[index + offset] as usize;
        }
        index += width;
        if length == 0 || index + length > data.len() {
            break;
        }
        out.push(&data[index..index + length]);
        index += length;
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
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
