//! Header-level checks against a libvpx-encoded keyframe asset
//! (64x64 solid frame, encoded with the libvpx-vp8 encoder as a
//! black-box oracle; see tests/vp8.ps1). Expected field values were
//! hand-traced from the RFC 6386 section 19.2 syntax.

use oc_vp8::booldec::BoolDecoder;
use oc_vp8::header::{
    parse_compressed_header, parse_uncompressed, FrameType, HeaderState,
};

fn kf64() -> Vec<u8> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/kf64.vp8");
    std::fs::read(path).expect("read the committed oc-vp8 keyframe asset")
}

#[test]
fn parses_uncompressed_keyframe_header() {
    let data = kf64();
    let (ftype, _version, show, w, h, off, part0) = parse_uncompressed(&data).unwrap();
    assert_eq!(ftype, FrameType::Key);
    assert!(show);
    assert_eq!((w, h), (64, 64));
    assert_eq!(off, 10);
    assert_eq!(part0, 23);
}

#[test]
fn parses_compressed_keyframe_header() {
    let data = kf64();
    let (ftype, version, show, w, h, off, part0) = parse_uncompressed(&data).unwrap();
    let mut dec = BoolDecoder::new(&data[off..off + part0]);
    let rest = &data[off + part0..];
    let mut state = HeaderState::new();
    let hdr = parse_compressed_header(
        &mut dec, ftype, version, show, w, h, part0, off, rest, &mut state,
    )
    .unwrap();
    // Hand-traced from the oracle stream (RFC 6386 section 19.2):
    // segmentation off; filter_type=0 (normal), level=1, sharpness=0,
    // adjustments enabled with ref deltas [2,0,-2,-2] and mode deltas
    // [4,-2,2,4]; one DCT partition; yac_qi=4 with all deltas zero.
    assert!(!state.segment.enabled);
    assert!(!state.loopfilter.use_simple);
    assert_eq!(state.loopfilter.level, 1);
    assert_eq!(state.loopfilter.sharpness, 0);
    assert!(state.loopfilter.delta_enabled);
    assert_eq!(state.loopfilter.ref_delta, [2, 0, -2, -2]);
    assert_eq!(state.loopfilter.mode_delta, [4, -2, 2, 4]);
    assert_eq!(state.quant.q_index, 4);
    assert_eq!(state.quant.y1_dc_delta, 0);
    assert_eq!(hdr.partition_sizes, vec![3]);
}

#[test]
fn bool_decoder_reproduces_literal_bytes() {
    // First partition bytes of the asset: at probability 128 the bool
    // decoder must reproduce the underlying bytes MSB-first.
    let data = kf64();
    let part = &data[10..33];
    let mut dec = BoolDecoder::new(part);
    let mut got = Vec::new();
    for _ in 0..part.len() {
        let mut byte = 0u32;
        for _ in 0..8 {
            byte = (byte << 1) | dec.read_bool(128);
        }
        got.push(byte as u8);
    }
    assert_eq!(got, part.to_vec());
}

#[test]
fn rejects_bad_keyframe_magic() {
    let mut data = kf64();
    data[3] = 0x00;
    assert!(parse_uncompressed(&data).is_err());
}

#[test]
fn parses_the_three_bit_version_and_rejects_reserved_ones() {
    let base = kf64();
    for version in 0..=7u32 {
        let mut data = base.clone();
        let raw = data[0] as u32 | ((data[1] as u32) << 8) | ((data[2] as u32) << 16);
        let raw = (raw & !(0x7 << 1)) | (version << 1);
        data[0] = raw as u8;
        data[1] = (raw >> 8) as u8;
        data[2] = (raw >> 16) as u8;
        let parsed = parse_uncompressed(&data);
        if version <= 3 {
            let (_, v, _, _, _, _, _) = parsed.unwrap();
            assert_eq!(v, version);
        } else {
            assert_eq!(
                parsed,
                Err(oc_vp8::Error::Unsupported(
                    "reserved VP8 bitstream version"
                ))
            );
        }
    }
}

#[test]
fn rejects_frames_over_the_area_cap() {
    let mut data = kf64();
    // 16383x16383: 14-bit dimensions are 0x3fff.
    data[6] = 0xff;
    data[7] = 0x3f;
    data[8] = 0xff;
    data[9] = 0x3f;
    assert_eq!(
        parse_uncompressed(&data),
        Err(oc_vp8::Error::Unsupported(
            "frames larger than 67 million samples"
        ))
    );
}
