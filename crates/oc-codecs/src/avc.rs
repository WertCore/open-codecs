//! H.264/AVC adapter over `oc-avc`.

use oc_avc::decoder::Decoder;
use oc_avc::nal::{split_annex_b, NalHeader};
use oc_avc::picture::Picture;
use oc_media::{fourcc, Chroma, Codec, CodecInfo, Config, Decoder as FrameDecoder, Frame, FrameInfo, Plane};

/// The AVC codec descriptor.
pub static AVC: Avc = Avc;

static INFO: CodecInfo = CodecInfo {
    id: "avc",
    name: "OC AVC Decoder",
    uid: [
        0x4f, 0x43, 0x41, 0x56, 0x43, 0x44, 0x45, 0x43, 0x31, 0x2d, 0x43, 0x4f, 0x44, 0x45, 0x43, 0x21,
    ],
    fourccs: &[
        fourcc(b"H264"),
        fourcc(b"h264"),
        fourcc(b"avc1"),
        fourcc(b"AVC1"),
        fourcc(b"DAVC"),
    ],
    extensions: &[".h264", ".264", ".avc"],
    // Progressive 8-bit 4:2:0/4:0:0 only (interlaced, 4:2:2/4:4:4 and high
    // bit depth are rejected): registering it as preferred would take
    // H.264 playback away from a decoder that handles every stream.
    preferred: false,
};

pub struct Avc;

impl Codec for Avc {
    fn info(&self) -> &'static CodecInfo {
        &INFO
    }

    fn create(&self) -> Box<dyn FrameDecoder> {
        // Frame threading: up to one picture per core (at most 8) in
        // flight, at the cost of that many frames of output latency.
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        Box::new(AvcDecoder {
            decoder: Decoder::with_threads(threads),
        })
    }

    fn parse_config(&self, extradata: &[u8]) -> Result<Config, String> {
        if extradata.is_empty() {
            return Ok(config_of(4, Vec::new()));
        }
        if extradata[0] == 1 && extradata.len() >= 7 {
            if let Some((length_size, parameter_sets)) = parse_avcc(extradata) {
                return Ok(config_of(length_size, parameter_sets));
            }
        }
        if starts_annex_b(extradata) {
            let parameter_sets = split_annex_b(extradata)
                .into_iter()
                .filter(|nal| matches!(nal_type(nal), Some(7 | 8)))
                .map(|nal| nal.to_vec())
                .collect();
            return Ok(config_of(4, parameter_sets));
        }
        Ok(config_of(4, Vec::new()))
    }

    fn split<'a>(&self, sample: &'a [u8], length_size: usize) -> Option<Vec<&'a [u8]>> {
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

struct AvcDecoder {
    decoder: Decoder,
}

impl FrameDecoder for AvcDecoder {
    fn decode(&mut self, nal: &[u8]) -> Result<Option<Frame>, String> {
        self.decoder
            .decode_nal(nal)
            .map(|picture| picture.map(frame_of))
            .map_err(|error| error.to_string())
    }

    fn flush(&mut self) -> Vec<Result<Frame, String>> {
        self.decoder
            .flush()
            .into_iter()
            .map(|picture| picture.map(frame_of).map_err(|error| error.to_string()))
            .collect()
    }
}

/// Crop the decoder's picture to its display window (7.4.2.1.1,
/// frame_crop_*_offset) and widen the 8-bit samples into the neutral
/// 16-bit frame.
fn frame_of(picture: Picture) -> Frame {
    let Picture {
        visible_width,
        visible_height,
        width,
        height,
        bit_depth,
        chroma_format_idc,
        crop_left,
        crop_top,
        y,
        u,
        v,
        ..
    } = picture;
    let chroma = Chroma::from_idc(chroma_format_idc);
    let (vw, vh) = if visible_width == 0 {
        (width, height)
    } else {
        (visible_width, visible_height)
    };
    let info = FrameInfo {
        width: vw,
        height: vh,
        bit_depth: bit_depth as u8,
        chroma,
    };
    // The window of `source` starting at (x0, y0), clipped to the plane.
    let crop = |source: &oc_avc::picture::Plane, x0: usize, y0: usize, w: usize, h: usize| {
        let (x0, y0) = (x0.min(source.width), y0.min(source.height));
        let w = w.min(source.width.saturating_sub(x0));
        let h = h.min(source.height.saturating_sub(y0));
        let mut data = Vec::with_capacity(w * h);
        for row in source.data.chunks_exact(source.width.max(1)).skip(y0).take(h) {
            data.extend(row[x0..x0 + w].iter().map(|&s| u16::from(s)));
        }
        Plane {
            stride: w,
            height: h,
            data,
        }
    };
    let (sx, sy) = chroma.subsampling();
    let (u, v) = match chroma {
        Chroma::Monochrome => (None, None),
        _ => {
            let (x0, y0) = (crop_left / sx, crop_top / sy);
            let (w, h) = (vw.div_ceil(sx), vh.div_ceil(sy));
            (Some(crop(&u, x0, y0, w, h)), Some(crop(&v, x0, y0, w, h)))
        }
    };
    let y = crop(&y, crop_left, crop_top, vw, vh);
    Frame {
        info: FrameInfo {
            width: y.stride,
            height: y.height,
            ..info
        },
        y,
        u,
        v,
    }
}

/// Build the codec configuration and pull the luma bit depth out of the SPS.
fn config_of(length_size: usize, parameter_sets: Vec<Vec<u8>>) -> Config {
    let bit_depth = parameter_sets.iter().find_map(|nal| {
        if nal_type(nal) == Some(7) {
            oc_avc::param::Sps::parse_nal(nal)
                .ok()
                .map(|sps| sps.bit_depth_luma as u8)
        } else {
            None
        }
    });
    let display_size = parameter_sets.iter().find_map(|nal| {
        if nal_type(nal) == Some(7) {
            oc_avc::param::Sps::parse_nal(nal)
                .ok()
                .map(|sps| {
                    let (width, height) = sps.visible_size();
                    (width as u32, height as u32)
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

/// Parse an AVCDecoderConfigurationRecord (avcC). Returns the length
/// prefix size and the SPS/PPS NAL units (without start codes).
fn parse_avcc(data: &[u8]) -> Option<(usize, Vec<Vec<u8>>)> {
    if data.len() < 7 || data[0] != 1 {
        return None;
    }
    let length_size = (data[4] & 0x03) as usize + 1;
    let num_sps = (data[5] & 0x1f) as usize;
    let mut pos = 6usize;
    let mut sets: Vec<Vec<u8>> = Vec::new();
    for _ in 0..num_sps {
        if pos + 2 > data.len() {
            return None;
        }
        let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2;
        if pos + len > data.len() {
            return None;
        }
        sets.push(data[pos..pos + len].to_vec());
        pos += len;
    }
    if pos >= data.len() {
        return None;
    }
    let num_pps = data[pos] as usize;
    pos += 1;
    for _ in 0..num_pps {
        if pos + 2 > data.len() {
            return None;
        }
        let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2;
        if pos + len > data.len() {
            return None;
        }
        sets.push(data[pos..pos + len].to_vec());
        pos += len;
    }
    Some((length_size, sets))
}

fn starts_annex_b(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

fn nal_type(nal: &[u8]) -> Option<u8> {
    NalHeader::parse(nal).ok().map(|header| header.nal_unit_type)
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
        // Reject lengths that cannot be NAL units: a forbidden zero bit
        // set means the width guess is wrong.
        if length < 1 || nal[0] & 0x80 != 0 {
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

    /// A slice-like NAL: header byte 0x61 (ref_idc=3, type=1) + payload.
    const SLICE: [u8; 4] = [0x61, 0x80, 0x12, 0x34];

    #[test]
    fn splits_a_length_prefixed_sample_at_every_width() {
        let sample = length_prefixed(4, &[&SLICE, &SLICE]);
        let nals = AVC.split(&sample, 4).unwrap();
        assert_eq!(nals, vec![&SLICE[..], &SLICE[..]]);
        let sample = length_prefixed(2, &[&SLICE, &SLICE]);
        let nals = AVC.split(&sample, 2).unwrap();
        assert_eq!(nals, vec![&SLICE[..], &SLICE[..]]);
    }

    #[test]
    fn splits_an_annex_b_sample() {
        let mut sample = vec![0, 0, 0, 1];
        sample.extend_from_slice(&SLICE);
        sample.extend_from_slice(&[0, 0, 1]);
        sample.extend_from_slice(&SLICE);
        let nals = AVC.split(&sample, 4).unwrap();
        assert_eq!(nals, vec![&SLICE[..], &SLICE[..]]);
    }

    #[test]
    fn garbage_has_no_framing() {
        assert!(AVC.split(&[0xde, 0xad, 0xbe, 0xef, 0x00], 4).is_none());
    }

    fn avcc(length_size_minus_one: u8) -> Vec<u8> {
        let mut record = vec![1u8, 66, 0xc0, 30];
        record.push(0b1111_1100 | length_size_minus_one);
        record.push(0b1110_0001);
        record.extend_from_slice(&3u16.to_be_bytes());
        record.extend_from_slice(&[0x67, 0x42, 0xc0]);
        record.push(1);
        record.extend_from_slice(&2u16.to_be_bytes());
        record.extend_from_slice(&[0x68, 0xcb]);
        record
    }

    #[test]
    fn parses_an_avcc_configuration_record() {
        let config = AVC.parse_config(&avcc(3)).unwrap();
        assert_eq!(config.length_size, 4);
        assert_eq!(config.parameter_sets.len(), 2);
        assert_eq!(config.parameter_sets[0], vec![0x67, 0x42, 0xc0]);
        assert_eq!(config.parameter_sets[1], vec![0x68, 0xcb]);
        let config = AVC.parse_config(&avcc(1)).unwrap();
        assert_eq!(config.length_size, 2);
    }

    #[test]
    fn parses_annex_b_extradata() {
        let mut extradata = vec![0, 0, 0, 1];
        extradata.extend_from_slice(&[0x67, 0x42, 0xc0]);
        extradata.extend_from_slice(&[0, 0, 1]);
        extradata.extend_from_slice(&[0x68, 0xcb]);
        let config = AVC.parse_config(&extradata).unwrap();
        assert_eq!(config.parameter_sets.len(), 2);
        assert_eq!(config.parameter_sets[1], vec![0x68, 0xcb]);
    }

    #[test]
    fn frames_are_cropped_to_the_display_window() {
        // 32x32 coded, cropped by 4 luma samples left and 2 top to 20x26.
        let mut picture = Picture::new(32, 32, 20, 26, 8, 1);
        picture.crop_left = 4;
        picture.crop_top = 2;
        for (i, s) in picture.y.data.iter_mut().enumerate() {
            *s = (i % 251) as u8;
        }
        for (i, s) in picture.u.data.iter_mut().enumerate() {
            *s = (i % 199) as u8;
        }
        let frame = frame_of(picture.clone());
        assert_eq!((frame.info.width, frame.info.height), (20, 26));
        assert_eq!((frame.y.stride, frame.y.height), (20, 26));
        assert_eq!(frame.y.data[0], picture.y.data[2 * 32 + 4] as u16);
        assert_eq!(frame.y.data[25 * 20 + 19], picture.y.data[27 * 32 + 23] as u16);
        let u = frame.u.unwrap();
        assert_eq!((u.stride, u.height), (10, 13));
        assert_eq!(u.data[0], picture.u.data[16 + 2] as u16);
    }

    #[test]
    fn a_damaged_last_picture_is_reported_by_flush() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../oc-avc/tests/data/main_cabac_b.264"
        );
        let mut data = std::fs::read(path).unwrap();
        let tail = data.len() - 30;
        data[tail..].fill(0xff);
        let mut decoder = AVC.create();
        let mut frames = 0;
        let mut errors = 0;
        let mut count = |result: Result<Frame, String>| match result {
            Ok(_) => frames += 1,
            Err(_) => errors += 1,
        };
        for nal in split_annex_b(&data) {
            if let Some(result) = decoder.decode(nal).transpose() {
                count(result);
            }
        }
        decoder.flush().into_iter().for_each(&mut count);
        assert_eq!((frames, errors), (9, 1));
    }

    #[test]
    fn empty_extradata_is_in_band_streaming() {
        let config = AVC.parse_config(&[]).unwrap();
        assert!(config.parameter_sets.is_empty());
        assert_eq!(config.length_size, 4);
    }
}
