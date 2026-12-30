//! AV1 adapter over `oc-av1`.
//!
//! The neutral [`Decoder`] contract is per-unit feeding, so one unit here is
//! one OBU (OBU header byte included, size field present only when the
//! framing carried one). [`Codec::split`] therefore accepts both framings
//! AV1 actually travels in: the low-overhead bitstream (`.obu`, and MP4
//! `av01` samples written the same way) and the ISOBMFF arrangement of
//! leb128-length-prefixed OBUs whose headers carry no size field.

use std::collections::VecDeque;

use oc_media::{
    fourcc, Chroma, Codec, CodecInfo, Config, Decoder as FrameDecoder, Frame, FrameInfo, Plane,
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

    fn create(&self) -> Box<dyn FrameDecoder> {
        Box::new(Av1Decoder {
            seq: None,
            state: oc_av1::DecoderState::new(),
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
    seq: Option<oc_av1::SequenceHeader>,
    state: oc_av1::DecoderState,
    pending: VecDeque<Frame>,
}

impl Av1Decoder {
    fn process(&mut self, obu: &oc_av1::Obu<'_>) -> Result<(), String> {
        match obu.obu_type {
            oc_av1::ObuType::SequenceHeader => {
                self.seq = Some(
                    oc_av1::sequence::parse_sequence_header(obu.payload)
                        .map_err(|error| error.to_string())?,
                );
                Ok(())
            }
            oc_av1::ObuType::Frame | oc_av1::ObuType::FrameHeader => {
                let seq = self
                    .seq
                    .as_ref()
                    .ok_or_else(|| "AV1 frame before the sequence header".to_string())?;
                if let Some(slot) = oc_av1::frame::peek_show_existing(seq, obu.payload) {
                    let img = self
                        .state
                        .display_frame(slot)
                        .ok_or_else(|| "show_existing_frame with no stored frame".to_string())?;
                    self.pending.push_back(frame_of(img, seq));
                    return Ok(());
                }
                let ctx = self.state.ref_context();
                let hdr = oc_av1::frame::parse_uncompressed_header_with_refs(
                    seq,
                    obu.payload,
                    obu.temporal_id,
                    obu.spatial_id,
                    &ctx,
                )
                .map_err(|error| error.to_string())?;
                let show = hdr.show_frame;
                let img = oc_av1::decode_frame_with_state(seq, &hdr, obu.payload, &mut self.state)
                    .map_err(|error| error.to_string())?;
                if show {
                    self.pending.push_back(frame_of(img, seq));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

impl FrameDecoder for Av1Decoder {
    fn decode(&mut self, unit: &[u8]) -> Result<Option<Frame>, String> {
        let obus = oc_av1::obu::parse_obus(unit).map_err(|error| error.to_string())?;
        for obu in &obus {
            self.process(obu)?;
        }
        Ok(self.pending.pop_front())
    }

    fn flush(&mut self) -> Vec<Result<Frame, String>> {
        self.pending.drain(..).map(Ok).collect()
    }
}

/// Move the decoder's tightly packed planes into the neutral frame.
fn frame_of(img: oc_av1::Decoded, seq: &oc_av1::SequenceHeader) -> Frame {
    let chroma = if seq.color.mono_chrome {
        Chroma::Monochrome
    } else if seq.color.subsampling_x && seq.color.subsampling_y {
        Chroma::Yuv420
    } else if seq.color.subsampling_x {
        Chroma::Yuv422
    } else {
        Chroma::Yuv444
    };
    let (subx, suby) = chroma.subsampling();
    let shift_x = subx.trailing_zeros() as usize;
    let shift_y = suby.trailing_zeros() as usize;
    let plane = |data: Vec<u16>, pw: usize, ph: usize| Plane {
        stride: pw,
        height: ph,
        data,
    };
    let (width, height) = (img.width, img.height);
    let pw = (width + (1 << shift_x) - 1) >> shift_x;
    let ph = (height + (1 << shift_y) - 1) >> shift_y;
    let [y, u, v] = img.planes;
    let (u, v) = if chroma == Chroma::Monochrome {
        (None, None)
    } else {
        (Some(plane(u, pw, ph)), Some(plane(v, pw, ph)))
    };
    Frame {
        info: FrameInfo {
            width,
            height,
            bit_depth: seq.color.bit_depth,
            chroma,
        },
        y: plane(y, width, height),
        u,
        v,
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
        let mut frame = None;
        for unit in units {
            frame = decoder.decode(unit).unwrap().or(frame);
        }
        let frame = frame.expect("the keyframe is shown");
        assert_eq!((frame.info.width, frame.info.height), (64, 64));
        assert_eq!(frame.info.bit_depth, 8);
        assert_eq!(frame.info.chroma, Chroma::Yuv420);
        assert_eq!(frame.y.data.len(), 64 * 64);
        assert_eq!(frame.u.expect("chroma plane present").data.len(), 32 * 32);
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
