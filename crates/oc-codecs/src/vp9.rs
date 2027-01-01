//! VP9 adapter over `oc-vp9`.
//!
//! The neutral [`Decoder`] contract is per-unit feeding, so one unit here
//! is one packet (one IVF frame, or one MP4 sample): a whole coded frame,
//! or a superframe holding several. [`Codec::split`] therefore accepts any
//! sample that starts with a VP9 frame marker, and the decoder splits
//! superframes itself.

use std::collections::VecDeque;

use oc_media::{fourcc, Chroma, Codec, CodecInfo, Color, Config, Decoder as FrameDecoder, Frame, FrameInfo, Plane};

/// The VP9 codec descriptor.
pub static VP9: Vp9 = Vp9;

static INFO: CodecInfo = CodecInfo {
    id: "vp9",
    name: "OC VP9 Decoder",
    uid: [
        0x3f, 0x8a, 0x1d, 0x72, 0xc4, 0x59, 0x4e, 0xa7, 0x90, 0x2b, 0x61, 0xd8, 0x05, 0x7c, 0xaa,
        0x19,
    ],
    fourccs: &[
        fourcc(b"VP90"),
        fourcc(b"VP91"),
        fourcc(b"VP92"),
        fourcc(b"vp09"),
    ],
    extensions: &[".vp9", ".ivf"],
    preferred: true,
};

pub struct Vp9;

impl Codec for Vp9 {
    fn info(&self) -> &'static CodecInfo {
        &INFO
    }

    fn create_with_threads(&self, _: usize) -> Box<dyn FrameDecoder> {
        Box::new(Vp9Decoder {
            state: oc_vp9::DecoderState::new(),
            pending: VecDeque::new(),
        })
    }

    fn parse_config(&self, extradata: &[u8]) -> Result<Config, String> {
        // A `vpcC` record: version(8), profile(2), level(5),
        // bit_depth(1), chroma_subsampling(3), full_range(1), ... VP9
        // carries no out-of-band parameter sets and samples are whole
        // packets, so the only payload worth surfacing is the bit depth.
        let bit_depth = if extradata.len() >= 2 && extradata[0] == 1 {
            Some(if extradata[1] & 0x01 != 0 { 10 } else { 8 })
        } else {
            None
        };
        Ok(Config {
            length_size: 0,
            parameter_sets: Vec::new(),
            bit_depth,
            display_size: None,
        })
    }

    fn split<'a>(&self, sample: &'a [u8], _length_size: usize) -> Option<Vec<&'a [u8]>> {
        // A VP9 packet starts with the 2-bit frame marker (0b10).
        if !sample.is_empty() && sample[0] >> 6 == 0b10 {
            Some(vec![sample])
        } else {
            None
        }
    }
}

struct Vp9Decoder {
    state: oc_vp9::DecoderState,
    pending: VecDeque<Frame>,
}

impl FrameDecoder for Vp9Decoder {
    fn decode(&mut self, unit: &[u8]) -> Result<Option<Frame>, String> {
        let frames = self
            .state
            .decode_packet(unit)
            .map_err(|error| error.to_string())?;
        for img in frames {
            self.pending.push_back(frame_of(img)?);
        }
        Ok(self.pending.pop_front())
    }

    fn flush(&mut self) -> Vec<Result<Frame, String>> {
        self.pending.drain(..).map(Ok).collect()
    }
}

/// Move the decoder's tightly packed planes into the neutral frame.
fn frame_of(img: oc_vp9::Decoded) -> Result<Frame, String> {
    let chroma = match (img.subsampling_x, img.subsampling_y) {
        (true, true) => Chroma::Yuv420,
        (true, false) => Chroma::Yuv422,
        (false, true) => Chroma::Yuv440,
        (false, false) => Chroma::Yuv444,
    };
    let (subx, suby) = chroma.subsampling();
    let shift_x = subx.trailing_zeros() as usize;
    let shift_y = suby.trailing_zeros() as usize;
    let (width, height) = (img.width as usize, img.height as usize);
    let pw = (width + (1 << shift_x) - 1) >> shift_x;
    let ph = (height + (1 << shift_y) - 1) >> shift_y;
    // The header only names the matrix. What it has no number for in H.273 is
    // unspecified.
    let color = Color {
        matrix: match img.color_space {
            1 | 3 => 6,
            2 => 1,
            4 => 7,
            5 => 9,
            7 => 0,
            _ => Color::UNSPECIFIED,
        },
        full_range: img.color_range,
        ..Color::default()
    };
    let [y, u, v] = img.planes;
    Ok(Frame {
        info: FrameInfo {
            width,
            height,
            bit_depth: img.bit_depth,
            chroma,
            color,
        },
        y: Plane::new(y, width, height),
        u: Some(Plane::new(u, pw, ph)),
        v: Some(Plane::new(v, pw, ph)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kf64() -> Vec<u8> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../oc-vp9/tests/data/kf64.vp9"
        );
        std::fs::read(path).expect("read the committed oc-vp9 keyframe asset")
    }

    #[test]
    fn splits_and_decodes_a_keyframe() {
        let data = kf64();
        let units = VP9.split(&data, 0).expect("the asset splits as one packet");
        assert_eq!(units.len(), 1);
        let mut decoder = VP9.create();
        let frame = decoder
            .decode(units[0])
            .unwrap()
            .expect("the keyframe is shown");
        assert_eq!((frame.info.width, frame.info.height), (64, 64));
        assert_eq!(frame.info.bit_depth, 8);
        assert_eq!(frame.info.chroma, Chroma::Yuv420);
        let u = frame.u.expect("chroma plane present");
        assert_eq!((frame.y.width(), frame.y.height()), (64, 64));
        assert_eq!((u.width(), u.height()), (32, 32));
    }

    #[test]
    fn frame_of_maps_440_subsampling() {
        let img = oc_vp9::Decoded {
            planes: [
                vec![7u16; 4 * 4],
                vec![8u16; 4 * 2],
                vec![9u16; 4 * 2],
            ],
            width: 4,
            height: 4,
            bit_depth: 8,
            subsampling_x: false,
            subsampling_y: true,
            color_space: 2,
            color_range: true,
        };
        let frame = frame_of(img).unwrap();
        assert_eq!(frame.info.chroma, Chroma::Yuv440);
        assert_eq!((frame.info.color.matrix, frame.info.color.full_range), (1, true));
        let u = frame.u.expect("chroma plane present");
        assert_eq!((u.width(), u.height()), (4, 2));
    }

    #[test]
    fn garbage_has_no_framing() {
        assert!(VP9.split(&[0xde, 0xad, 0xbe, 0xef, 0x00], 0).is_none());
        assert!(VP9.split(&[], 0).is_none());
    }

    #[test]
    fn parses_a_vpcc_configuration_record() {
        // version=1, profile=0, level=1, bit_depth bit set (10-bit).
        let record = [1u8, 0b0000_0001, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let config = VP9.parse_config(&record).unwrap();
        assert_eq!(config.bit_depth, Some(10));
        assert_eq!(config.length_size, 0);
        assert!(config.parameter_sets.is_empty());
    }

    #[test]
    fn empty_extradata_is_in_band_streaming() {
        let config = VP9.parse_config(&[]).unwrap();
        assert!(config.parameter_sets.is_empty());
        assert_eq!(config.bit_depth, None);
    }
}
