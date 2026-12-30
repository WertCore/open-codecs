//! VVC / H.266 adapter over `oc-vvc`.
//!
//! The underlying decoder parses parameter sets, picture headers
//! and slice headers in full and decodes CABAC slice data for the
//! implemented intra scope (see `oc-vvc` module docs); features
//! outside that scope are rejected with named unsupported errors
//! which this adapter surfaces verbatim.

use oc_media::{fourcc, Chroma, Codec, CodecInfo, Config, Decoder as FrameDecoder, Frame, FrameInfo, Plane};
use oc_vvc::nal::{NAL_PPS, NAL_SPS, NAL_VPS};
use oc_vvc::Decoder;

/// The VVC codec descriptor.
pub static VVC: Vvc = Vvc;

static INFO: CodecInfo = CodecInfo {
    id: "vvc",
    name: "OC VVC Decoder",
    uid: [
        0x4f, 0x43, 0x56, 0x56, 0x43, 0x44, 0x45, 0x43, 0x31, 0x2d, 0x43, 0x4f, 0x44, 0x45, 0x43, 0x21,
    ],
    fourccs: &[fourcc(b"vvc1"), fourcc(b"VVC1")],
    extensions: &[".vvc", ".266"],
    // Intra-only preview: do not make packaged apps prefer it over a
    // complete system or Store decoder.
    preferred: false,
};

pub struct Vvc;

impl Codec for Vvc {
    fn info(&self) -> &'static CodecInfo {
        &INFO
    }

    fn create(&self) -> Box<dyn FrameDecoder> {
        Box::new(VvcDecoder {
            decoder: Decoder::new(),
        })
    }

    fn parse_config(&self, extradata: &[u8]) -> Result<Config, String> {
        if extradata.is_empty() {
            return Ok(Config {
                length_size: 4,
                parameter_sets: Vec::new(),
                bit_depth: None,
                display_size: None,
            });
        }
        if oc_vvc::nal::starts_annex_b(extradata) {
            let parameter_sets: Vec<Vec<u8>> = oc_vvc::nal::split_annex_b(extradata)
                .into_iter()
                .filter(|nal| {
                    matches!(
                        oc_vvc::nal::NalHeader::parse(nal).map(|h| h.nuh_unit_type),
                        Ok(NAL_VPS | NAL_SPS | NAL_PPS)
                    )
                })
                .map(|nal| nal.to_vec())
                .collect();
            let bit_depth = parameter_sets.iter().find_map(|nal| {
                if oc_vvc::nal::NalHeader::parse(nal).map(|h| h.nuh_unit_type) == Ok(NAL_SPS) {
                    oc_vvc::param::Sps::parse_nal(nal)
                        .ok()
                        .map(|sps| sps.bit_depth_luma() as u8)
                } else {
                    None
                }
            });
            return Ok(Config {
                length_size: 4,
                parameter_sets,
                bit_depth,
                display_size: None,
            });
        }
        Err("vvcC extradata parsing not implemented; use in-band Annex-B parameter sets".to_string())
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
        if oc_vvc::nal::starts_annex_b(sample) {
            let nals = oc_vvc::nal::split_annex_b(sample);
            if !nals.is_empty() {
                return Some(nals);
            }
        }
        None
    }
}

struct VvcDecoder {
    decoder: Decoder,
}

fn frame_from_picture(pic: oc_vvc::Picture) -> Frame {
    let chroma = Chroma::from_idc(pic.chroma_format_idc);
    let make_plane = |idx: usize| -> Option<Plane> {
        pic.planes.get(idx).map(|(w, h, data)| Plane {
            stride: *w as usize,
            height: *h as usize,
            data: data.clone(),
        })
    };
    let y = make_plane(0).unwrap_or(Plane {
        stride: 0,
        height: 0,
        data: Vec::new(),
    });
    Frame {
        info: FrameInfo {
            width: pic.width as usize,
            height: pic.height as usize,
            bit_depth: pic.bit_depth_luma as u8,
            chroma,
        },
        y,
        u: if chroma == Chroma::Monochrome {
            None
        } else {
            make_plane(1)
        },
        v: if chroma == Chroma::Monochrome {
            None
        } else {
            make_plane(2)
        },
    }
}

impl FrameDecoder for VvcDecoder {
    fn decode(&mut self, nal: &[u8]) -> Result<Option<Frame>, String> {
        match self.decoder.decode_nal(nal) {
            Ok(Some(pic)) => Ok(Some(frame_from_picture(pic))),
            Ok(None) => Ok(None),
            Err(error) => Err(error.to_string()),
        }
    }

    fn flush(&mut self) -> Vec<Result<Frame, String>> {
        self.decoder
            .flush()
            .into_iter()
            .map(frame_from_picture)
            .map(Ok)
            .collect()
    }
}

/// Every NAL unit of `data`, or `None` when `width` does not fit.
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
        if length < 2 || index + length > data.len() {
            return None;
        }
        let nal = &data[index..index + length];
        // A VVC NAL header is two bytes: forbidden_zero_bit must be
        // clear and nuh_temporal_id_plus1 must be non-zero.
        if nal[0] & 0x80 != 0 || nal[1] & 0x07 == 0 {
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

    // SPS/PPS-shaped headers (types 15/16, temporal_id_plus1 1) with
    // a dummy payload byte; framing tests do not parse the payload.
    const SPS_LIKE: [u8; 3] = [0x00, 0x79, 0x80];
    const PPS_LIKE: [u8; 3] = [0x00, 0x81, 0x80];

    #[test]
    fn splits_a_length_prefixed_sample() {
        let sample = length_prefixed(4, &[&SPS_LIKE, &PPS_LIKE]);
        let nals = VVC.split(&sample, 4).unwrap();
        assert_eq!(nals, vec![&SPS_LIKE[..], &PPS_LIKE[..]]);
    }

    #[test]
    fn splits_an_annex_b_sample() {
        let mut sample = vec![0, 0, 0, 1];
        sample.extend_from_slice(&SPS_LIKE);
        sample.extend_from_slice(&[0, 0, 1]);
        sample.extend_from_slice(&PPS_LIKE);
        let nals = VVC.split(&sample, 4).unwrap();
        assert_eq!(nals, vec![&SPS_LIKE[..], &PPS_LIKE[..]]);
    }

    #[test]
    fn garbage_has_no_framing() {
        assert!(VVC.split(&[0xde, 0xad, 0xbe, 0xef, 0x00], 4).is_none());
        assert!(VVC.split(&[], 4).is_none());
    }

    #[test]
    fn parses_annex_b_extradata_parameter_sets() {
        let mut extradata = vec![0, 0, 0, 1];
        extradata.extend_from_slice(&SPS_LIKE);
        extradata.extend_from_slice(&[0, 0, 1]);
        extradata.extend_from_slice(&PPS_LIKE);
        let config = VVC.parse_config(&extradata).unwrap();
        assert_eq!(config.length_size, 4);
        assert_eq!(config.parameter_sets.len(), 2);
        // The dummy SPS payload is truncated, so no bit depth is
        // claimed rather than guessed.
        assert_eq!(config.bit_depth, None);
    }

    #[test]
    fn empty_extradata_is_in_band_streaming() {
        let config = VVC.parse_config(&[]).unwrap();
        assert!(config.parameter_sets.is_empty());
        assert_eq!(config.length_size, 4);
    }

    #[test]
    fn registry_resolves_vvc1() {
        let found = crate::find_by_fourcc(fourcc(b"vvc1")).expect("vvc1 resolves");
        assert_eq!(found.info().id, "vvc");
        let found = crate::find_by_fourcc(fourcc(b"VVC1")).expect("VVC1 resolves");
        assert_eq!(found.info().id, "vvc");
    }
}
