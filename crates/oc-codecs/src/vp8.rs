//! VP8 adapter over `oc-vp8`.
//!
//! One unit here is one packet (one IVF frame, or one MP4 sample): a
//! whole coded frame. [`Codec::split`] therefore accepts any sample
//! whose first byte carries a plausible VP8 frame tag (version field
//! 0..=3).

use std::sync::Arc;

use oc_media::{
    fourcc, Buffer, Chroma, Codec, CodecInfo, Color, Config, Decoder as FrameDecoder, Frame, FrameInfo,
    Plane, Samples,
};
use oc_vp8::Picture;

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

    fn create_with_threads(&self, threads: usize) -> Box<dyn FrameDecoder> {
        Box::new(Vp8Decoder {
            state: oc_vp8::DecoderState::with_threads(threads),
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
}

impl FrameDecoder for Vp8Decoder {
    fn decode(&mut self, unit: &[u8]) -> Result<Option<Frame>, String> {
        self.state
            .decode_packet(unit)
            .map(|picture| picture.map(frame_of))
            .map_err(|error| error.to_string())
    }

    fn flush(&mut self) -> Vec<Result<Frame, String>> {
        self.state
            .flush()
            .into_iter()
            .map(|picture| picture.map(frame_of).map_err(|error| error.to_string()))
            .collect()
    }
}

/// The samples of a picture where the decoder has them.
struct Shared(Picture);

impl Buffer for Shared {
    fn samples(&self, component: usize) -> Samples<'_> {
        Samples::Bytes(self.0.samples(component))
    }
}

/// The part of a picture to display. VP8 is always 8-bit 4:2:0.
fn frame_of(picture: Picture) -> Frame {
    let info = FrameInfo {
        width: picture.width as usize,
        height: picture.height as usize,
        bit_depth: 8,
        chroma: Chroma::Yuv420,
        // The only one it has (RFC 6386, section 9.2).
        color: Color {
            matrix: 6,
            ..Color::default()
        },
    };
    let planes = [0, 1, 2].map(|plane| (picture.stride(plane), picture.plane_size(plane)));
    let buffer: Arc<dyn Buffer> = Arc::new(Shared(picture));
    let plane = |component: usize| {
        let (stride, (width, height)) = planes[component];
        Plane::of(Arc::clone(&buffer), component, stride, [0, 0, width, height])
    };
    Frame {
        info,
        y: plane(0),
        u: Some(plane(1)),
        v: Some(plane(2)),
    }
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
        let frame = VP8
            .create_with_threads(1)
            .decode(units[0])
            .unwrap()
            .expect("the keyframe is shown");
        // With more threads it may only come at the end.
        let mut decoder = VP8.create();
        let mut frames = Vec::from_iter(decoder.decode(units[0]).transpose());
        frames.extend(decoder.flush());
        assert_eq!(frames.len(), 1);
        assert!(frames[0].is_ok());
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
