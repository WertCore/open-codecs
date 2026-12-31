//! VP8 adapter over `oc-vp8`.
//!
//! One unit here is one packet (one IVF frame, or one MP4 sample): a
//! whole coded frame. [`Codec::split`] therefore accepts any sample
//! whose first byte carries a plausible VP8 frame tag (version field
//! 0..=3).

use std::collections::VecDeque;

use oc_media::{fourcc, Chroma, Codec, CodecInfo, Color, Config, Decoder as FrameDecoder, Frame, FrameInfo, Plane};

/// The VP8 codec descriptor.
pub static VP8: Vp8 = Vp8;

static INFO: CodecInfo = CodecInfo {
    id: "vp8",
    name: "OC VP8 Decoder",
    uid: [
        0x7e, 0x41, 0x9c, 0x28, 0x53, 0xb6, 0x4d, 0x03, 0x8f, 0xd2, 0x17, 0x6a, 0xc4, 0x05,
        0x92, 0x3b,
    ],
    fourccs: &[fourcc(b"VP80"), fourcc(b"vp08")],
    extensions: &[".vp8", ".ivf"],
    preferred: true,
};

pub struct Vp8;

impl Codec for Vp8 {
    fn info(&self) -> &'static CodecInfo {
        &INFO
    }

    fn create_with_threads(&self, _: usize) -> Box<dyn FrameDecoder> {
        Box::new(Vp8Decoder {
            state: oc_vp8::DecoderState::new(),
            pending: VecDeque::new(),
        })
    }

    fn parse_config(&self, _extradata: &[u8]) -> Result<Config, String> {
        // VP8 carries no out-of-band parameter sets and samples are
        // whole packets; the stream is 8-bit 4:2:0 by definition.
        Ok(Config {
            length_size: 0,
            parameter_sets: Vec::new(),
            bit_depth: Some(8),
            display_size: None,
        })
    }

    fn split<'a>(&self, sample: &'a [u8], _length_size: usize) -> Option<Vec<&'a [u8]>> {
        // Frame tag: frame type (1 bit), version (3 bits, RFC 6386 s9.1
        // defines 0..=3; 4..=7 are reserved and rejected by the decoder),
        // show_frame (1 bit), part size (19 bits).
        if sample.len() >= 3 && ((sample[0] >> 1) & 0x7) <= 3 {
            Some(vec![sample])
        } else {
            None
        }
    }
}

struct Vp8Decoder {
    state: oc_vp8::DecoderState,
    pending: VecDeque<Frame>,
}

impl FrameDecoder for Vp8Decoder {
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
/// VP8 is always 8-bit 4:2:0.
fn frame_of(img: oc_vp8::Decoded) -> Result<Frame, String> {
    let (width, height) = (img.width as usize, img.height as usize);
    let pw = (width + 1) / 2;
    let ph = (height + 1) / 2;
    let [y, u, v] = img.planes;
    Ok(Frame {
        info: FrameInfo {
            width,
            height,
            bit_depth: img.bit_depth,
            chroma: Chroma::Yuv420,
            // The only one it has (RFC 6386, section 9.2).
            color: Color {
                matrix: 6,
                ..Color::default()
            },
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
            "/../oc-vp8/tests/data/kf64.vp8"
        );
        std::fs::read(path).expect("read the committed oc-vp8 keyframe asset")
    }

    #[test]
    fn splits_and_decodes_a_keyframe() {
        let data = kf64();
        let units = VP8.split(&data, 0).expect("the asset splits as one packet");
        assert_eq!(units.len(), 1);
        let mut decoder = VP8.create();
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
    fn garbage_has_no_framing() {
        assert!(VP8.split(&[0xde, 0xad, 0xbe, 0xef, 0x00], 0).is_none());
        assert!(VP8.split(&[], 0).is_none());
    }

    #[test]
    fn empty_extradata_is_in_band_streaming() {
        let config = VP8.parse_config(&[]).unwrap();
        assert!(config.parameter_sets.is_empty());
        assert_eq!(config.bit_depth, Some(8));
        assert_eq!(config.length_size, 0);
    }

    #[test]
    fn registry_resolves_vp08_to_vp8() {
        // `vp08` is VP8's ISO-BMFF tag (moved here from the VP9
        // adapter's list, where it was mis-claimed).
        let found = crate::find_by_fourcc(fourcc(b"vp08")).expect("vp08 resolves");
        assert_eq!(found.info().id, "vp8");
        let found = crate::find_by_fourcc(fourcc(b"VP80")).expect("VP80 resolves");
        assert_eq!(found.info().id, "vp8");
        let vp09 = crate::find_by_fourcc(fourcc(b"vp09")).map(|codec| codec.info().id);
        assert_eq!(vp09, cfg!(feature = "vp9").then_some("vp9"));
    }
}
