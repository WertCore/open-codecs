//! MJPEG adapter over `oc-mjpeg`.
//!
//! One unit here is one container sample: a whole JPEG frame, as an AVI
//! chunk, a Matroska block or one frame of a `.mjpeg` stream holds it, or the
//! two fields of an interlaced one, which come out as one picture.
//! [`Codec::split`] therefore accepts any sample that has a start of image
//! marker, padding before it included.
//!
//! Every frame is coded on its own, so with several threads one frame is
//! decoded per thread. The headers are still read in stream order before a
//! frame is handed over, because a frame may rely on tables that an earlier
//! one stated and that the thread that hands out frames must have seen.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use oc_media::{fourcc, Chroma, Codec, CodecInfo, Config, Decoder as FrameDecoder, Frame, FrameInfo, Plane};
use oc_mjpeg::Container;
use oc_threads::Workers;

/// The MJPEG codec descriptor.
pub static MJPEG: Mjpeg = Mjpeg;

static INFO: CodecInfo = CodecInfo {
    id: "mjpeg",
    name: "OC MJPEG Decoder",
    uid: [
        0x43, 0xbe, 0xc0, 0xc3, 0xe6, 0x62, 0x4f, 0xf9, 0x96, 0x19, 0x5d, 0x88, 0x92, 0x61, 0xe9,
        0x15,
    ],
    // `MJPG` is the AVI and DirectShow tag, `jpeg` the ISO BMFF one, and
    // `mjpa` that of QuickTime for frames in two fields (Motion JPEG A).
    fourccs: &[fourcc(b"MJPG"), fourcc(b"jpeg"), fourcc(b"mjpa")],
    extensions: &[".mjpeg", ".mjpg"],
    preferred: true,
};

pub struct Mjpeg;

impl Codec for Mjpeg {
    fn info(&self) -> &'static CodecInfo {
        &INFO
    }

    fn create_with_threads(&self, threads: usize) -> Box<dyn FrameDecoder> {
        Box::new(MjpegDecoder::new(threads))
    }

    fn parse_config(&self, extradata: &[u8]) -> Result<Config, String> {
        // The format block of an AVI stream ends in padding, in an AVI1
        // structure, or in a JPEG that holds nothing but the quantization
        // and Huffman tables (the OpenDML way of stating them once). Only
        // the last is anything to decode: it goes out as a parameter set,
        // which every integration feeds through `decode` before the first
        // frame, and which decodes to no picture.
        let parameter_sets = if oc_mjpeg::is_jpeg(extradata) {
            vec![extradata.to_vec()]
        } else {
            Vec::new()
        };
        Ok(Config {
            length_size: 0,
            parameter_sets,
            bit_depth: Some(8),
            display_size: None,
        })
    }

    fn split<'a>(&self, sample: &'a [u8], _length_size: usize) -> Option<Vec<&'a [u8]>> {
        oc_mjpeg::frame_start(sample).map(|_| vec![sample])
    }
}

/// How frames reach the decoder: on the calling thread, or one per worker.
enum Handoff {
    Inline,
    Threaded {
        workers: Workers<oc_mjpeg::Decoder>,
        /// One receiver per frame handed out, the oldest first.
        in_flight: VecDeque<Receiver<Result<Shown, String>>>,
    },
}

/// The decoder behind [`MJPEG`], for who knows more of the stream than a unit
/// says, or wants damaged pictures.
pub struct MjpegDecoder {
    /// Reads the headers of every frame, in stream order.
    state: oc_mjpeg::Decoder,
    container: Container,
    handoff: Handoff,
}

/// A frame, and what is wrong with it if it is damaged.
pub type Shown = (Frame, Option<String>);

impl MjpegDecoder {
    pub fn new(threads: usize) -> MjpegDecoder {
        let handoff = if threads > 1 {
            Handoff::Threaded {
                workers: Workers::new(threads),
                in_flight: VecDeque::new(),
            }
        } else {
            Handoff::Inline
        };
        MjpegDecoder {
            state: oc_mjpeg::Decoder::new(),
            container: Container::default(),
            handoff,
        }
    }

    /// Takes damaged frames, too: they are grey where they could not be
    /// decoded, instead of errors.
    pub fn tolerate_damage(&mut self) {
        self.state.tolerate_damage(true);
    }

    /// What the container says of the pictures, from the next unit on.
    pub fn set_container(&mut self, container: Container) {
        self.container = container;
    }

    /// [`FrameDecoder::decode`], with what is wrong with the frame.
    pub fn decode_shown(&mut self, unit: &[u8]) -> Result<Option<Shown>, String> {
        let prepared = match self.state.prepare_sample(unit) {
            // Tables without a frame: nothing to show for it.
            Ok(None) => return Ok(None),
            Ok(Some(prepared)) => Ok(prepared),
            Err(error) => Err(error.to_string()),
        };
        let container = self.container;
        match &mut self.handoff {
            Handoff::Inline => prepared.and_then(|mut decoder| decode(&mut decoder, unit, &container)).map(Some),
            Handoff::Threaded { workers, in_flight } => {
                let (send, receive) = mpsc::channel();
                match prepared {
                    Ok(prepared) => {
                        let data = unit.to_vec();
                        workers.run(move |decoder| {
                            *decoder = prepared;
                            let _ = send.send(decode(decoder, &data, &container));
                        });
                    }
                    // Comes out in its turn, like any other.
                    Err(error) => {
                        let _ = send.send(Err(error));
                    }
                }
                in_flight.push_back(receive);
                if in_flight.len() >= workers.count() {
                    self.take_oldest()
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// [`FrameDecoder::flush`], with what is wrong with each frame.
    pub fn flush_shown(&mut self) -> Vec<Result<Shown, String>> {
        let mut frames = Vec::new();
        while matches!(&self.handoff, Handoff::Threaded { in_flight, .. } if !in_flight.is_empty()) {
            frames.extend(self.take_oldest().transpose());
        }
        frames
    }

    /// Waits for the oldest frame handed out and takes its result.
    fn take_oldest(&mut self) -> Result<Option<Shown>, String> {
        let Handoff::Threaded { in_flight, .. } = &mut self.handoff else {
            return Ok(None);
        };
        let Some(receive) = in_flight.pop_front() else {
            return Ok(None);
        };
        match receive.recv() {
            Ok(result) => result.map(Some),
            // The worker was lost before it answered.
            Err(_) => Err("MJPEG decoder thread ended without a result".to_string()),
        }
    }
}

impl FrameDecoder for MjpegDecoder {
    fn decode(&mut self, unit: &[u8]) -> Result<Option<Frame>, String> {
        Ok(self.decode_shown(unit)?.map(|(frame, _)| frame))
    }

    fn flush(&mut self) -> Vec<Result<Frame, String>> {
        let frames = self.flush_shown();
        frames.into_iter().map(|shown| shown.map(|(frame, _)| frame)).collect()
    }
}

fn decode(decoder: &mut oc_mjpeg::Decoder, unit: &[u8], container: &Container) -> Result<Shown, String> {
    let picture = decoder.decode_sample(unit, container).map_err(|error| error.to_string())?;
    let mut picture = picture.ok_or("no MJPEG frame in the sample")?;
    let damage = picture.damage.take().map(|error| error.to_string());
    Ok((frame_of(picture)?, damage))
}

/// Moves the decoder's planes into the neutral frame.
fn frame_of(picture: oc_mjpeg::Picture) -> Result<Frame, String> {
    let chroma = chroma_of(&picture)?;
    let mut planes = picture.planes.into_iter();
    let luma = planes.next().expect("a decoded frame has a luma plane");
    Ok(Frame {
        info: FrameInfo {
            width: picture.width,
            height: picture.height,
            bit_depth: picture.precision.min(8) as u8,
            chroma,
        },
        y: plane_of(luma),
        u: planes.next().map(plane_of),
        v: planes.next().map(plane_of),
    })
}

/// The plane over the component's block-aligned store: the picture part of
/// it, which shares the store.
fn plane_of(plane: oc_mjpeg::Plane) -> Plane {
    let [width, height] = [plane.width(), plane.height()];
    let (data, stride) = plane.into_parts();
    Plane::of(Arc::new(data), 0, stride, [0, 0, width, height])
}

/// The chroma sampling of a decoded frame, when [`Chroma`] can name it.
/// Sampling factors the frame has but [`Chroma`] cannot say, such as 4:1:1,
/// are rejected by name here and nowhere else: the decoder reconstructs
/// every component whatever its factors.
fn chroma_of(picture: &oc_mjpeg::Picture) -> Result<Chroma, String> {
    let two_components =
        || "unsupported MJPEG feature: a frame with two components has no YUV layout".to_string();
    match picture.sampling.as_slice() {
        [_] => Ok(Chroma::Monochrome),
        [luma, cb, cr] => {
            if cb != cr {
                return Err(
                    "unsupported MJPEG feature: chroma components with different sampling factors"
                        .to_string(),
                );
            }
            let ratio = |max: u8, part: u8| (max % part == 0).then_some(max / part);
            match (ratio(luma.0, cb.0), ratio(luma.1, cb.1)) {
                (Some(1), Some(1)) => Ok(Chroma::Yuv444),
                (Some(2), Some(1)) => Ok(Chroma::Yuv422),
                (Some(1), Some(2)) => Ok(Chroma::Yuv440),
                (Some(2), Some(2)) => Ok(Chroma::Yuv420),
                _ => Err(format!(
                    "unsupported MJPEG feature: {}x{} luma against {}x{} chroma sampling",
                    luma.0, luma.1, cb.0, cb.1
                )),
            }
        }
        [_, _] => Err(two_components()),
        _ => Err("unsupported MJPEG feature: a frame with four or more components".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 32x32 4:2:0 still coded by FFmpeg's MJPEG encoder, one of the
    /// frames committed under `oc-mjpeg/tests`.
    fn still() -> Vec<u8> {
        fixture("data/still32.jpg")
    }

    /// What oc-mjpeg makes of the still: the committed golden output.
    fn golden() -> Vec<u8> {
        fixture("golden/still32.yuv")
    }

    /// What FFmpeg's decoder makes of it: the committed oracle output.
    fn oracle() -> Vec<u8> {
        fixture("oracle/still32.yuv")
    }

    fn fixture(relative: &str) -> Vec<u8> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../oc-mjpeg/tests/");
        std::fs::read(format!("{path}{relative}")).unwrap_or_else(|error| panic!("read {relative}: {error}"))
    }

    #[test]
    fn splits_and_decodes_a_frame() {
        let data = still();
        let units = MJPEG.split(&data, 0).expect("the sample splits as one frame");
        assert_eq!(units.len(), 1);
        let mut decoder = MJPEG.create_with_threads(1);
        let frame = decoder.decode(units[0]).unwrap().expect("the frame is shown");
        assert_eq!((frame.info.width, frame.info.height), (32, 32));
        assert_eq!(frame.info.bit_depth, 8);
        assert_eq!(frame.info.chroma, Chroma::Yuv420);
        let (u, v) = (frame.u.expect("Cb plane"), frame.v.expect("Cr plane"));
        assert_eq!((u.width(), u.height()), (16, 16));
        assert_eq!((v.width(), v.height()), (16, 16));
        assert!(decoder.flush().is_empty());
    }

    #[test]
    fn the_samples_are_the_committed_ones() {
        let mut decoder = MJPEG.create_with_threads(1);
        let frame = decoder.decode(&still()).unwrap().unwrap();
        let mut planar = Vec::new();
        frame.write_planar(&mut planar);
        assert_eq!(planar, golden());
    }

    #[test]
    fn the_samples_are_within_one_of_ffmpeg_s() {
        // T.81 A.3.3 fixes the inverse DCT as a sum and no finite
        // realisation of it. oc-mjpeg rounds that sum to nearest; FFmpeg's
        // integer approximation lands one off it on about one sample in a
        // hundred. Nowhere further: a layout or entropy decoding
        // difference would show up as a larger difference.
        let mut decoder = MJPEG.create_with_threads(1);
        let frame = decoder.decode(&still()).unwrap().unwrap();
        let mut planar = Vec::new();
        frame.write_planar(&mut planar);
        let (oracle, mut differing) = (oracle(), 0);
        assert_eq!(planar.len(), oracle.len());
        for (ours, theirs) in planar.iter().zip(&oracle) {
            differing += usize::from(ours != theirs);
            assert!(ours.abs_diff(*theirs) <= 1, "{ours} vs {theirs}");
        }
        // A difference of one is the transform's; many more than one in a
        // hundred would be a layout the oracle reads differently.
        assert!(differing * 20 < planar.len(), "{differing} of {} differ", planar.len());
    }

    #[test]
    fn several_threads_give_the_same_frames_in_the_same_order() {
        let data = still();
        let single: Vec<_> = {
            let mut decoder = MJPEG.create_with_threads(1);
            (0..9).map(|_| decoder.decode(&data).unwrap().unwrap()).collect()
        };
        let mut threaded = MJPEG.create_with_threads(4);
        let mut frames = Vec::new();
        for _ in 0..9 {
            if let Some(frame) = threaded.decode(&data).unwrap() {
                frames.push(frame);
            }
        }
        frames.extend(threaded.flush().into_iter().map(Result::unwrap));
        assert_eq!(frames.len(), single.len());
        for (threaded, single) in frames.iter().zip(&single) {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            threaded.write_planar(&mut a);
            single.write_planar(&mut b);
            assert_eq!(a, b);
        }
    }

    /// The two fields of a frame, 16 by 16 each, as an AVI file has them.
    fn fields() -> [Vec<u8>; 2] {
        let first = fixture("data/avi1_field.jpg");
        let polarity = first.windows(4).position(|name| name == b"AVI1").unwrap() + 4;
        let mut second = first.clone();
        assert_eq!(second[polarity], 1);
        second[polarity] = 2;
        [first, second]
    }

    #[test]
    fn two_fields_are_one_frame() {
        let sample = fields().concat();
        for threads in [1, 3] {
            let mut decoder = MjpegDecoder::new(threads);
            let mut frames: Vec<_> = (0..5).filter_map(|_| decoder.decode(&sample).unwrap()).collect();
            frames.extend(decoder.flush().into_iter().map(Result::unwrap));
            assert_eq!(frames.len(), 5);
            for frame in frames {
                assert_eq!((frame.info.width, frame.info.height), (16, 32));
                let (mut woven, field) = (Vec::new(), fixture("golden/avi1_field.yuv"));
                frame.write_planar(&mut woven);
                // Both are the same picture, so every line is there twice.
                let doubled: Vec<u8> = field.chunks(16).flat_map(|line| [line, line].concat()).collect();
                assert_eq!(woven, doubled);
            }
        }
    }

    #[test]
    fn errors_come_in_their_turn_with_any_number_of_threads() {
        let good = still();
        let units: [&[u8]; 6] = [&good, b"\xFF\xD8\xFF\xDA\0\x02", &good, &good[..good.len() - 90], &good, b"none"];
        let of = |threads, tolerant| {
            let mut decoder = MjpegDecoder::new(threads);
            if tolerant {
                decoder.tolerate_damage();
            }
            let mut shown: Vec<_> = units.iter().filter_map(|unit| decoder.decode_shown(unit).transpose()).collect();
            shown.extend(decoder.flush_shown());
            shown
                .into_iter()
                .map(|shown| {
                    shown.map(|(frame, damage)| {
                        let mut planar = Vec::new();
                        frame.write_planar(&mut planar);
                        (planar, damage)
                    })
                })
                .collect::<Vec<_>>()
        };
        for tolerant in [false, true] {
            let single = of(1, tolerant);
            assert_eq!(single.len(), units.len());
            for threads in [2, 3, 8] {
                assert!(of(threads, tolerant) == single, "{threads} threads");
            }
            assert!(single[0].is_ok() && single[1].is_err() && single[2] == single[0] && single[5].is_err());
            match &single[3] {
                Ok((_, damage)) => assert!(tolerant && damage.is_some()),
                Err(error) => assert!(!tolerant && error == "truncated entropy-coded segment"),
            }
        }
    }

    #[test]
    fn garbage_has_no_framing() {
        assert!(MJPEG.split(&[0xde, 0xad, 0xbe, 0xef], 0).is_none());
        assert!(MJPEG.split(&[], 0).is_none());
        // Padding before the start of image marker is fine.
        let mut padded = vec![0u8; 4];
        padded.extend(still());
        assert_eq!(MJPEG.split(&padded, 0).map(|units| units.len()), Some(1));
    }

    #[test]
    fn extradata_is_a_table_stream_or_nothing() {
        let config = MJPEG.parse_config(&[]).unwrap();
        assert!(config.parameter_sets.is_empty());
        assert_eq!(config.bit_depth, Some(8));
        assert_eq!(config.length_size, 0);
        // An AVI1 structure is not a JPEG stream.
        let config = MJPEG.parse_config(b"AVI1\0\0\0\0\0").unwrap();
        assert!(config.parameter_sets.is_empty());
        // A stream of only tables changes the decoder and shows nothing.
        let tables = fixture("exotic/tables.jpg");
        let config = MJPEG.parse_config(&tables).unwrap();
        assert_eq!(config.parameter_sets, vec![tables.clone()]);
        // The frame committed next to it states no tables of its own, and
        // decodes once they were fed: to what the stream of both gives.
        let frame = fixture("exotic/abbreviated.jpg");
        let mut decoder = MJPEG.create_with_threads(1);
        assert_eq!(
            decoder.decode(&frame).unwrap_err(),
            "malformed JPEG: component uses a quantization table that is not defined"
        );
        let units = MJPEG.split(&config.parameter_sets[0], 0).unwrap();
        assert!(decoder.decode(units[0]).unwrap().is_none());
        let shown = decoder.decode(&frame).unwrap().expect("the frame is shown");
        let mut planar = Vec::new();
        shown.write_planar(&mut planar);
        assert_eq!(planar, fixture("golden/abbreviated.yuv"));
    }

    #[test]
    fn layouts_the_frame_cannot_name_are_refused_by_name() {
        // oc-mjpeg reconstructs every sampling the specification has;
        // `Chroma` names four of them. The rest stop at the frame, by name.
        for (file, message) in [
            ("exotic/sampling411.jpg", "unsupported MJPEG feature: 4x1 luma against 1x1 chroma sampling"),
            ("exotic/sampling4x4.jpg", "unsupported MJPEG feature: 4x4 luma against 1x1 chroma sampling"),
            ("exotic/twocomponents.jpg", "unsupported MJPEG feature: a frame with two components has no YUV layout"),
        ] {
            let mut decoder = MJPEG.create_with_threads(1);
            assert_eq!(decoder.decode(&fixture(file)).unwrap_err(), message, "{file}");
        }
        // 4:4:0, 4:2:2 and greyscale have names.
        let mut decoder = MJPEG.create_with_threads(1);
        // 32x32 at 4:4:0: the chroma is half as high and as wide.
        let frame = decoder.decode(&fixture("data/sampling440.jpg")).unwrap().unwrap();
        assert_eq!(frame.info.chroma, Chroma::Yuv440);
        let u = frame.u.expect("Cb plane");
        assert_eq!((u.width(), u.height()), (32, 16));
        let frame = decoder.decode(&fixture("data/still33x17.jpg")).unwrap().unwrap();
        assert_eq!(frame.info.chroma, Chroma::Yuv422);
        let frame = decoder.decode(&fixture("data/gray16.jpg")).unwrap().unwrap();
        assert_eq!(frame.info.chroma, Chroma::Monochrome);
        assert!(frame.u.is_none() && frame.v.is_none());
        // The same frame with several threads: it is handed out like any
        // other, and the refusal comes back in its turn.
        let mut threaded = MJPEG.create_with_threads(2);
        assert!(threaded.decode(&fixture("exotic/sampling411.jpg")).unwrap().is_none());
        assert_eq!(
            threaded.decode(&fixture("data/still32.jpg")).unwrap_err(),
            "unsupported MJPEG feature: 4x1 luma against 1x1 chroma sampling"
        );
        assert_eq!(threaded.flush().len(), 1);
    }

    #[test]
    fn registry_resolves_the_tags_to_mjpeg() {
        let found = crate::find_by_fourcc(fourcc(b"MJPG")).expect("MJPG resolves");
        assert_eq!(found.info().id, "mjpeg");
        for tag in [b"jpeg", b"mjpa"] {
            assert_eq!(crate::find_by_fourcc(fourcc(tag)).map(|codec| codec.info().id), Some("mjpeg"));
        }
        assert_eq!(
            crate::for_avi_codec(oc_avi::Codec::Mjpeg).map(|codec| codec.info().id),
            Some("mjpeg")
        );
    }
}
