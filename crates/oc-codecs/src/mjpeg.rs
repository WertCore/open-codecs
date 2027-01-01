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
use oc_mjpeg::{Colour, Container};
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
    // `mjpa` that of QuickTime for frames in two fields (Motion JPEG A). Those
    // of `mjpb` have no markers. `MJLS` is JPEG-LS in AVI files.
    fourccs: &[fourcc(b"MJPG"), fourcc(b"jpeg"), fourcc(b"mjpa"), fourcc(b"mjpb"), fourcc(b"MJLS")],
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
        let known = oc_mjpeg::is_motion_jpeg_b(sample) || oc_mjpeg::frame_start(sample).is_some();
        known.then(|| vec![sample])
    }
}

/// How frames reach the decoder: on the calling thread, or one per worker.
enum Handoff<T> {
    Inline,
    Threaded {
        workers: Workers<oc_mjpeg::Decoder>,
        /// One receiver per frame handed out, the oldest first.
        in_flight: VecDeque<Receiver<Result<Shown<T>, String>>>,
    },
}

/// The decoder behind [`MJPEG`], for who knows more of the stream than a unit
/// says, or wants damaged pictures, or something else than frames.
pub struct MjpegDecoder<T = Frame> {
    /// Reads the headers of every frame, in stream order.
    state: oc_mjpeg::Decoder,
    container: Container,
    /// What becomes of a picture, on the thread that decoded it.
    make: fn(oc_mjpeg::Picture) -> Result<T, String>,
    handoff: Handoff<T>,
}

/// A frame, and what is wrong with it if it is damaged.
pub type Shown<T = Frame> = (T, Option<String>);

impl MjpegDecoder {
    pub fn new(threads: usize) -> MjpegDecoder {
        MjpegDecoder::with(threads, frame_of)
    }
}

impl<T: Send + 'static> MjpegDecoder<T> {
    /// A decoder that hands out what `make` makes of the pictures.
    pub fn with(threads: usize, make: fn(oc_mjpeg::Picture) -> Result<T, String>) -> MjpegDecoder<T> {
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
            make,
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
    pub fn decode_shown(&mut self, unit: &[u8]) -> Result<Option<Shown<T>>, String> {
        let converted = match oc_mjpeg::is_motion_jpeg_b(unit) {
            true => oc_mjpeg::from_motion_jpeg_b(unit).map(Some),
            false => Ok(None),
        };
        let unit = match &converted {
            Ok(Some(converted)) => converted,
            _ => unit,
        };
        let prepared = match converted.as_ref().map_err(Clone::clone).and_then(|_| self.state.prepare_sample(unit)) {
            // Tables without a frame: nothing to show for it.
            Ok(None) => return Ok(None),
            Ok(Some(prepared)) => Ok(prepared),
            Err(error) => Err(error.to_string()),
        };
        let (container, make) = (self.container, self.make);
        match &mut self.handoff {
            Handoff::Inline => prepared.and_then(|mut decoder| decode(&mut decoder, unit, &container, make)).map(Some),
            Handoff::Threaded { workers, in_flight } => {
                let (send, receive) = mpsc::channel();
                match prepared {
                    Ok(prepared) => {
                        let data = unit.to_vec();
                        workers.run(move |decoder| {
                            *decoder = prepared;
                            let _ = send.send(decode(decoder, &data, &container, make));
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
    pub fn flush_shown(&mut self) -> Vec<Result<Shown<T>, String>> {
        let mut frames = Vec::new();
        while matches!(&self.handoff, Handoff::Threaded { in_flight, .. } if !in_flight.is_empty()) {
            frames.extend(self.take_oldest().transpose());
        }
        frames
    }

    /// Waits for the oldest frame handed out and takes its result.
    fn take_oldest(&mut self) -> Result<Option<Shown<T>>, String> {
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

fn decode<T>(
    decoder: &mut oc_mjpeg::Decoder,
    unit: &[u8],
    container: &Container,
    make: fn(oc_mjpeg::Picture) -> Result<T, String>,
) -> Result<Shown<T>, String> {
    let picture = decoder.decode_sample(unit, container).map_err(|error| error.to_string())?;
    let mut picture = picture.ok_or("no MJPEG frame in the sample")?;
    let damage = picture.damage.take().map(|error| error.to_string());
    Ok((make(picture)?, damage))
}

/// Moves the decoder's planes into the neutral frame, which has luma and
/// chroma: other colours are converted to these.
pub fn frame_of(picture: oc_mjpeg::Picture) -> Result<Frame, String> {
    let (width, height) = (picture.width, picture.height);
    let frame = |chroma, planes: [Option<Plane>; 3]| {
        let [y, u, v] = planes;
        Frame {
            info: FrameInfo { width, height, bit_depth: picture.precision, chroma },
            y: y.expect("a decoded frame has a plane"),
            u,
            v,
        }
    };
    match (picture.colour, &picture.planes[..]) {
        (Colour::Grey, _) => {
            let mut planes = picture.planes.into_iter().map(plane_of);
            Ok(frame(Chroma::Monochrome, [planes.next(), None, None]))
        }
        (Colour::YCbCr, [luma, cb, cr]) => {
            // Frames count from the luma plane, which must be the largest.
            let sizes = [cb, cr].map(|plane| (plane.width(), plane.height()));
            let chroma = CHROMA.into_iter().find(|chroma| {
                let (across, down) = chroma.subsampling();
                let size = (width.div_ceil(across), height.div_ceil(down));
                sizes == [size; 2] && is_sampled(&picture.sampling, (across, down))
            });
            match chroma {
                Some(chroma) => {
                    let mut planes = picture.planes.into_iter().map(plane_of);
                    Ok(frame(chroma, [planes.next(), planes.next(), planes.next()]))
                }
                // Every sample is still there, some of them more than once.
                None => {
                    let (width, height) = full_size(&picture);
                    let planes = [luma, cb, cr].map(|plane| Some(spread(plane, width, height)));
                    let mut frame = frame(Chroma::Yuv444, planes);
                    (frame.info.width, frame.info.height) = (width, height);
                    Ok(frame)
                }
            }
        }
        (Colour::Rgb | Colour::Cmyk | Colour::Ycck, _) => {
            let (width, height) = full_size(&picture);
            let planes = match picture.precision {
                0..=8 => to_luma_and_chroma(&picture, width, height, |sample| sample as u8)
                    .map(|samples| Some(Plane::new(samples, width, height))),
                _ => to_luma_and_chroma(&picture, width, height, |sample| sample)
                    .map(|samples| Some(Plane::new(samples, width, height))),
            };
            let mut frame = frame(Chroma::Yuv444, planes);
            (frame.info.width, frame.info.height) = (width, height);
            Ok(frame)
        }
        _ => Err("unsupported MJPEG feature: components that nothing says the colours of".to_string()),
    }
}

/// The samplings that a frame can have a name for.
const CHROMA: [Chroma; 6] =
    [Chroma::Yuv420, Chroma::Yuv422, Chroma::Yuv444, Chroma::Yuv440, Chroma::Yuv411, Chroma::Yuv410];

/// Whether the chroma components have so many times fewer samples than luma.
fn is_sampled(sampling: &[(u8, u8)], (across, down): (usize, usize)) -> bool {
    let luma = (usize::from(sampling[0].0), usize::from(sampling[0].1));
    let of = |chroma: &(u8, u8)| (usize::from(chroma.0) * across, usize::from(chroma.1) * down);
    sampling[1..].iter().all(|chroma| of(chroma) == luma)
}

/// The size of the largest component.
fn full_size(picture: &oc_mjpeg::Picture) -> (usize, usize) {
    let largest = |size: fn(&oc_mjpeg::Plane) -> usize| picture.planes.iter().map(size).max().unwrap_or(0);
    (largest(oc_mjpeg::Plane::width), largest(oc_mjpeg::Plane::height))
}

/// Where the sample of a component is that covers `at` of `full` samples.
fn nearest(at: usize, size: usize, full: usize) -> usize {
    at * size / full
}

fn sample(plane: &oc_mjpeg::Plane, x: usize, y: usize) -> u16 {
    match plane.bits() {
        0..=8 => plane.row(y)[x].into(),
        _ => plane.wide_row(y)[x],
    }
}

/// The component with as many samples as the largest one.
fn spread(plane: &oc_mjpeg::Plane, width: usize, height: usize) -> Plane {
    fn samples<T>(plane: &oc_mjpeg::Plane, width: usize, height: usize, store: fn(u16) -> T) -> Vec<T> {
        let mut samples = Vec::with_capacity(width * height);
        for y in 0..height {
            let y = nearest(y, plane.height(), height);
            samples.extend((0..width).map(|x| store(sample(plane, nearest(x, plane.width(), width), y))));
        }
        samples
    }
    match plane.bits() {
        0..=8 => Plane::new(samples(plane, width, height, |sample| sample as u8), width, height),
        _ => Plane::new(samples(plane, width, height, |sample| sample), width, height),
    }
}

/// The lines of a picture as red, green and blue, with as many bits as the
/// samples have. Those of RGB are as they were coded. YCbCr is converted by
/// ITU-T T.871 and rounded, CMYK and YCCK as [`frame_of`] does it. Components
/// with fewer samples than others have each more than once.
pub fn rgb_lines(picture: &oc_mjpeg::Picture, mut line: impl FnMut(&[[u16; 3]])) -> Result<(), String> {
    if picture.colour == Colour::Unknown {
        return Err("unsupported MJPEG feature: components that nothing says the colours of".to_string());
    }
    let largest = f64::from((1u32 << picture.precision) - 1);
    let to_sample = |value: f64| (value + 0.5).clamp(0.0, largest) as u16;
    let (width, height) = full_size(picture);
    let mut samples = Vec::with_capacity(width);
    for y in 0..height {
        samples.clear();
        samples.extend((0..width).map(|x| light(picture, (width, height), x, y).map(to_sample)));
        line(&samples);
    }
    Ok(())
}

/// Red, green and blue at a place of a picture with as many samples as its
/// largest component. Ink takes light away in proportion, as there is no
/// profile to ask.
fn light(picture: &oc_mjpeg::Picture, (width, height): (usize, usize), x: usize, y: usize) -> [f64; 3] {
    let largest = f64::from((1u32 << picture.precision) - 1);
    let middle = f64::from(1u32 << (picture.precision - 1));
    let mut parts = [0.0; 4];
    for (part, plane) in parts.iter_mut().zip(&picture.planes) {
        let (x, y) = (nearest(x, plane.width(), width), nearest(y, plane.height(), height));
        *part = f64::from(sample(plane, x, y));
    }
    let [a, b, c, black] = parts;
    // ITU-T T.871.
    let from_luma = || {
        let (cb, cr) = (b - middle, c - middle);
        [a + 1.402 * cr, a - 0.344_136 * cb - 0.714_136 * cr, a + 1.772 * cb]
    };
    match picture.colour {
        Colour::Grey => [a; 3],
        Colour::YCbCr => from_luma(),
        // No ink is the largest sample.
        Colour::Cmyk => [a, b, c].map(|light| light * black / largest),
        Colour::Ycck => from_luma().map(|ink| (largest - ink.clamp(0.0, largest)) * black / largest),
        _ => [a, b, c],
    }
}

/// RGB, CMYK and YCCK as luma and chroma with the full range (ITU-T T.871).
fn to_luma_and_chroma<T>(
    picture: &oc_mjpeg::Picture,
    width: usize,
    height: usize,
    store: fn(u16) -> T,
) -> [Vec<T>; 3] {
    let largest = f64::from((1u32 << picture.precision) - 1);
    let middle = f64::from(1u32 << (picture.precision - 1));
    let to_sample = |value: f64| store((value + 0.5).clamp(0.0, largest) as u16);
    let mut planes: [Vec<T>; 3] = [0; 3].map(|_| Vec::with_capacity(width * height));
    for y in 0..height {
        for x in 0..width {
            let [r, g, b] = light(picture, (width, height), x, y);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            planes[0].push(to_sample(luma));
            planes[1].push(to_sample((b - luma) / 1.772 + middle));
            planes[2].push(to_sample((r - luma) / 1.402 + middle));
        }
    }
    planes
}

/// The plane over the component's block-aligned store: the picture part of
/// it, which shares the store.
fn plane_of(plane: oc_mjpeg::Plane) -> Plane {
    let size = [0, 0, plane.width(), plane.height()];
    match plane.bits() {
        0..=8 => {
            let (data, stride) = plane.into_parts();
            Plane::of(Arc::new(data), 0, stride, size)
        }
        _ => {
            let (data, stride) = plane.into_wide_parts();
            Plane::of(Arc::new(data), 0, stride, size)
        }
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

    fn decoded(data: &[u8]) -> Frame {
        MJPEG.create_with_threads(1).decode(data).unwrap().expect("the frame is shown")
    }

    fn row(frame: &Frame, component: usize, y: usize) -> Vec<u16> {
        let plane = frame.plane(component).expect("a plane");
        (0..plane.width()).map(|x| plane.row(y).get(x)).collect()
    }

    #[test]
    fn every_sampling_has_a_layout() {
        for (file, chroma, size) in [
            ("data/sampling440.jpg", Chroma::Yuv440, (32, 16)),
            ("data/still33x17.jpg", Chroma::Yuv422, (17, 17)),
            ("exotic/sampling411.jpg", Chroma::Yuv411, (12, 16)),
            ("exotic/sampling4x4.jpg", Chroma::Yuv410, (8, 8)),
        ] {
            let data = fixture(file);
            let frame = decoded(&data);
            let u = frame.u.as_ref().expect("Cb plane");
            assert_eq!((frame.info.chroma, (u.width(), u.height())), (chroma, size), "{file}");
            let planes = oc_mjpeg::decode(&data).unwrap().planes;
            let mut planar = Vec::new();
            frame.write_planar(&mut planar);
            assert_eq!(planar, planes.iter().flat_map(|plane| plane.to_packed()).collect::<Vec<_>>());
        }
        let frame = decoded(&fixture("data/gray16.jpg"));
        assert!(frame.info.chroma == Chroma::Monochrome && frame.u.is_none() && frame.v.is_none());
        // Three luma samples for each chroma sample have no name: all are there
        // as often as it takes.
        let data = fixture("exotic/sampling3x2.jpg");
        let (frame, picture) = (decoded(&data), oc_mjpeg::decode(&data).unwrap());
        assert_eq!((frame.info.chroma, frame.info.width, frame.info.height), (Chroma::Yuv444, 33, 17));
        for y in 0..17 {
            let of = |n: usize, x: usize, y: usize| u16::from(picture.planes[n].row(y)[x]);
            assert_eq!(row(&frame, 0, y), (0..33).map(|x| of(0, x, y)).collect::<Vec<_>>());
            assert_eq!(row(&frame, 1, y), (0..33).map(|x| of(1, x / 3, y * 9 / 17)).collect::<Vec<_>>());
        }
        let mut decoder = MJPEG.create_with_threads(1);
        assert_eq!(
            decoder.decode(&fixture("exotic/twocomponents.jpg")).unwrap_err(),
            "unsupported MJPEG feature: components that nothing says the colours of"
        );
    }

    #[test]
    fn samples_of_more_bits_stay_as_they_are() {
        let data = fixture("processes/progressive_12.jpg");
        let (frame, picture) = (decoded(&data), oc_mjpeg::decode(&data).unwrap());
        assert_eq!((frame.info.bit_depth, frame.info.chroma), (12, Chroma::Yuv420));
        for (n, plane) in picture.planes.iter().enumerate() {
            for y in 0..plane.height() {
                assert_eq!(row(&frame, n, y), plane.wide_row(y));
            }
        }
    }

    #[test]
    fn other_colours_become_luma_and_chroma() {
        let data = fixture("processes/lossless_1_8.jpg");
        let (frame, picture) = (decoded(&data), oc_mjpeg::decode(&data).unwrap());
        assert_eq!((frame.info.chroma, frame.info.width, frame.info.height), (Chroma::Yuv444, 37, 26));
        for y in 0..26 {
            for x in 0..37 {
                let [r, g, b] = [0, 1, 2].map(|n| f64::from(picture.planes[n].row(y)[x]));
                let [luma, cb, cr] = [0, 1, 2].map(|n| f64::from(row(&frame, n, y)[x]));
                let back = [
                    luma + 1.402 * (cr - 128.0),
                    luma - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0),
                    luma + 1.772 * (cb - 128.0),
                ];
                for (light, back) in [r, g, b].iter().zip(back) {
                    assert!((light - back).abs() < 1.5, "{x}, {y}: {light} {back}");
                }
            }
        }
    }

    #[test]
    fn registry_resolves_the_tags_to_mjpeg() {
        let found = crate::find_by_fourcc(fourcc(b"MJPG")).expect("MJPG resolves");
        assert_eq!(found.info().id, "mjpeg");
        for tag in [b"jpeg", b"mjpa", b"mjpb"] {
            assert_eq!(crate::find_by_fourcc(fourcc(tag)).map(|codec| codec.info().id), Some("mjpeg"));
        }
        assert_eq!(
            crate::for_avi_codec(oc_avi::Codec::Mjpeg).map(|codec| codec.info().id),
            Some("mjpeg")
        );
    }
}
