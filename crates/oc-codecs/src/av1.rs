//! AV1 adapter over `oc-av1`.
//!
//! The neutral [`Decoder`] contract is per-unit feeding, so one unit here is
//! one OBU (OBU header byte included, size field present only when the
//! framing carried one). [`Codec::split`] therefore accepts both framings
//! AV1 actually travels in: the low-overhead bitstream (`.obu`, and MP4
//! `av01` samples written the same way) and the ISOBMFF arrangement of
//! leb128-length-prefixed OBUs whose headers carry no size field.

use std::collections::VecDeque;
use std::sync::Arc;

use oc_av1::{Output, PlaneRef};
use oc_media::{
    fourcc, Buffer, Chroma, Codec, Color, CodecInfo, Config, Decoder as FrameDecoder, Frame, FrameInfo,
    Plane, Samples,
};

/// The AV1 codec descriptor.
pub static AV1: Av1 = Av1;

static INFO: CodecInfo = CodecInfo {
    id: "av1",
    name: "OC AV1 Decoder",
    uid: [
        0x9e, 0x41, 0x7c, 0x2a, 0x55, 0xd3, 0x4b, 0x08, 0xa6, 0x1f, 0x77, 0xc0, 0x39, 0xe2, 0x5d,
        0x14,
    ],
    fourccs: &[fourcc(b"AV01"), fourcc(b"av01")],
    extensions: &[".av1", ".obu"],
    preferred: true,
};

pub struct Av1;

impl Codec for Av1 {
    fn info(&self) -> &'static CodecInfo {
        &INFO
    }

    fn create_with_threads(&self, threads: usize) -> Box<dyn FrameDecoder> {
        Box::new(Av1Decoder {
            decoder: oc_av1::Decoder::with_threads(threads),
            pending: VecDeque::new(),
        })
    }

    fn parse_config(&self, extradata: &[u8]) -> Result<Config, String> {
        if extradata.is_empty() {
            return Ok(empty_config());
        }
        // An `av1C` record is a four byte header followed by the framed
        // configuration OBUs; the variant with a 32-bit length in between
        // and a bare OBU stream are both recognised.
        for start in [4usize, 8, 0] {
            if extradata.len() <= start {
                continue;
            }
            if let Some(config) = config_from_obus(&extradata[start..]) {
                return Ok(config);
            }
        }
        Err("unrecognized AV1 configuration record".to_string())
    }

    fn split<'a>(&self, sample: &'a [u8], _length_size: usize) -> Option<Vec<&'a [u8]>> {
        walk_framed_obus(sample)
            .or_else(|| walk_leb128_obus(sample))
            .or_else(|| {
                // One OBU whose size field is absent: the whole sample.
                match oc_av1::obu::parse_obus(sample) {
                    Ok(obus) if !obus.is_empty() => Some(vec![sample]),
                    _ => None,
                }
            })
    }
}

struct Av1Decoder {
    decoder: oc_av1::Decoder,
    /// What a unit of several OBUs had to report beyond its first picture.
    pending: VecDeque<Result<Frame, String>>,
}

impl FrameDecoder for Av1Decoder {
    fn decode(&mut self, unit: &[u8]) -> Result<Option<Frame>, String> {
        let obus = oc_av1::obu::parse_obus(unit).map_err(|error| error.to_string())?;
        for obu in &obus {
            let next = self.decoder.decode_output(obu).transpose();
            self.pending.extend(next.map(reported));
        }
        self.pending.pop_front().transpose()
    }

    fn flush(&mut self) -> Vec<Result<Frame, String>> {
        let rest = std::iter::from_fn(|| self.decoder.finish().transpose()).map(reported);
        self.pending.drain(..).chain(rest).collect()
    }
}

fn reported(output: oc_av1::Result<Output>) -> Result<Frame, String> {
    output.map(frame_of).map_err(|error| error.to_string())
}

/// The samples of a picture where the decoder has them.
struct Shared(Output);

impl Buffer for Shared {
    fn samples(&self, component: usize) -> Samples<'_> {
        match self.0.plane(component) {
            PlaneRef::Bytes { samples, .. } => Samples::Bytes(samples),
            PlaneRef::Words { samples, .. } => Samples::Words(samples),
        }
    }
}

fn frame_of(output: Output) -> Frame {
    let color = output.color();
    let chroma = match (color.mono_chrome, color.subsampling_x, color.subsampling_y) {
        (true, ..) => Chroma::Monochrome,
        (_, true, true) => Chroma::Yuv420,
        (_, true, false) => Chroma::Yuv422,
        _ => Chroma::Yuv444,
    };
    let info = FrameInfo {
        width: output.width(),
        height: output.height(),
        bit_depth: color.bit_depth,
        chroma,
        color: Color {
            primaries: color.color_primaries,
            transfer: color.transfer_characteristics,
            matrix: color.matrix_coefficients,
            full_range: color.color_range,
        },
    };
    let layout = [0, 1, 2].map(|c| {
        let (PlaneRef::Bytes { stride, .. } | PlaneRef::Words { stride, .. }) = output.plane(c);
        let (width, height) = output.plane_size(c);
        (stride, [0, 0, width, height])
    });
    let buffer: Arc<dyn Buffer> = Arc::new(Shared(output));
    let plane = |c: usize| Plane::of(Arc::clone(&buffer), c, layout[c].0, layout[c].1);
    let has_chroma = chroma != Chroma::Monochrome;
    Frame {
        info,
        y: plane(0),
        u: has_chroma.then(|| plane(1)),
        v: has_chroma.then(|| plane(2)),
    }
}

fn empty_config() -> Config {
    Config {
        length_size: 0,
        parameter_sets: Vec::new(),
        bit_depth: None,
        display_size: None,
    }
}

/// Pull the sequence header out of a run of framed OBUs, if one is there.
fn config_from_obus(data: &[u8]) -> Option<Config> {
    let obus = oc_av1::obu::parse_obus(data).ok()?;
    let seq_obu = obus
        .iter()
        .find(|obu| matches!(obu.obu_type, oc_av1::ObuType::SequenceHeader))?;
    let seq = oc_av1::sequence::parse_sequence_header(seq_obu.payload).ok()?;
    // Feed the sequence header back as a size-less framed OBU, the same
    // shape `split` produces for ISOBMFF samples.
    let mut unit = vec![0x08u8];
    unit.extend_from_slice(seq_obu.payload);
    Some(Config {
        length_size: 0,
        parameter_sets: vec![unit],
        bit_depth: Some(seq.color.bit_depth),
        display_size: Some((seq.max_frame_width, seq.max_frame_height)),
    })
}

/// Every OBU in `sample` exactly as framed (`obu_has_size_field` included).
fn walk_framed_obus(sample: &[u8]) -> Option<Vec<&[u8]>> {
    let mut out = Vec::new();
    let mut index = 0usize;
    while index < sample.len() {
        let start = index;
        let header = sample[index];
        index += 1;
        if header & 0x81 != 0 || (header >> 3) & 0x0f == 0 {
            return None;
        }
        if header & 0x04 != 0 {
            index += 1;
            if index > sample.len() {
                return None;
            }
        }
        if header & 0x02 != 0 {
            let (size, used) = read_leb128(&sample[index..])?;
            index += used;
            index += size;
        } else {
            index = sample.len();
        }
        if index > sample.len() {
            return None;
        }
        out.push(&sample[start..index]);
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// ISOBMFF arrangement: leb128 lengths in front of size-less OBU headers.
fn walk_leb128_obus(sample: &[u8]) -> Option<Vec<&[u8]>> {
    let mut out = Vec::new();
    let mut index = 0usize;
    while index < sample.len() {
        let (size, used) = read_leb128(&sample[index..])?;
        index += used;
        if size == 0 || index + size > sample.len() {
            return None;
        }
        let header = sample[index];
        if header & 0x81 != 0 || (header >> 3) & 0x0f == 0 {
            return None;
        }
        out.push(&sample[index..index + size]);
        index += size;
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn read_leb128(data: &[u8]) -> Option<(usize, usize)> {
    let mut value = 0usize;
    let mut shift = 0u32;
    for (i, byte) in data.iter().enumerate() {
        if i == 8 {
            return None;
        }
        value |= ((byte & 0x7f) as usize) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            return Some((value, i + 1));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kf64() -> Vec<u8> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../oc-av1/tests/data/kf64.obu"
        );
        std::fs::read(path).expect("read the committed oc-av1 keyframe asset")
    }

    fn leb128(mut value: usize) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                return out;
            }
        }
    }

    fn framed_seq_obu() -> (Vec<u8>, Vec<u8>) {
        // (framed OBU exactly as in the asset, bare payload)
        let data = kf64();
        let obus = oc_av1::obu::parse_obus(&data).unwrap();
        let seq = obus
            .iter()
            .find(|obu| matches!(obu.obu_type, oc_av1::ObuType::SequenceHeader))
            .unwrap();
        let mut framed = vec![0x0au8];
        framed.extend_from_slice(&leb128(seq.payload.len()));
        framed.extend_from_slice(seq.payload);
        (framed, seq.payload.to_vec())
    }

    #[test]
    fn splits_a_low_overhead_stream_and_decodes_it() {
        let data = kf64();
        let units = AV1.split(&data, 0).expect("the asset splits as OBUs");
        assert!(units.len() >= 3, "TD, sequence header and frame expected");
        let mut decoder = AV1.create();
        let mut frames: Vec<Frame> = Vec::new();
        for unit in units {
            frames.extend(decoder.decode(unit).unwrap());
        }
        frames.extend(decoder.flush().into_iter().map(Result::unwrap));
        assert_eq!(frames.len(), 1, "the keyframe is shown");
        let frame = frames.remove(0);
        assert_eq!((frame.info.width, frame.info.height), (64, 64));
        assert_eq!(frame.info.bit_depth, 8);
        assert_eq!(frame.info.chroma, Chroma::Yuv420);
        let u = frame.u.expect("chroma plane present");
        assert_eq!((frame.y.width(), frame.y.height()), (64, 64));
        assert_eq!((u.width(), u.height()), (32, 32));
    }

    #[test]
    fn splits_an_isobmff_leb128_sample() {
        let obu: [u8; 4] = [0x08, 0x11, 0x22, 0x33];
        let mut sample = leb128(obu.len());
        sample.extend_from_slice(&obu);
        let mut sample2 = sample.clone();
        sample2.extend_from_slice(&leb128(obu.len()));
        sample2.extend_from_slice(&obu);
        let units = AV1.split(&sample2, 0).expect("leb128 walk fits");
        assert_eq!(units, vec![&obu[..], &obu[..]]);
    }

    #[test]
    fn garbage_has_no_framing() {
        assert!(AV1.split(&[0xde, 0xad, 0xbe, 0xef, 0x00], 0).is_none());
        assert!(AV1.split(&[], 0).is_none());
    }

    #[test]
    fn parses_an_av1c_configuration_record() {
        let (framed, payload) = framed_seq_obu();
        let mut record = vec![0x81u8, 0x00, 0x0c, 0x00];
        record.extend_from_slice(&framed);
        let config = AV1.parse_config(&record).unwrap();
        assert_eq!(config.bit_depth, Some(8));
        assert_eq!(config.parameter_sets.len(), 1);
        assert_eq!(config.parameter_sets[0][0], 0x08);
        assert_eq!(&config.parameter_sets[0][1..], payload.as_slice());
    }

    #[test]
    fn empty_extradata_is_in_band_streaming() {
        let config = AV1.parse_config(&[]).unwrap();
        assert!(config.parameter_sets.is_empty());
        assert_eq!(config.bit_depth, None);
    }
}
