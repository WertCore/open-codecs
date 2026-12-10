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
