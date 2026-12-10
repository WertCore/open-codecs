//! Header-level checks against a libvpx-encoded keyframe asset
//! (64x64 solid frame, encoded with the libvpx-vp8 encoder as a
//! black-box oracle; see tests/vp8.ps1).

use oc_vp8::booldec::BoolDecoder;
use oc_vp8::header::{parse_compressed_header, parse_uncompressed, FrameType, HeaderState};

fn kf64() -> Vec<u8> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/kf64.vp8");
    std::fs::read(path).expect("read the committed oc-vp8 keyframe asset")
}

#[test]
fn parses_uncompressed_keyframe_header() {
    let data = kf64();
    let (ftype, show, w, h, off, part1) = parse_uncompressed(&data).unwrap();
    assert_eq!(ftype, FrameType::Key);
    assert!(show);
    assert_eq!((w, h), (64, 64));
    assert_eq!(off, 11);
    assert_eq!(part1, 23);
}

#[test]
fn parses_compressed_keyframe_header() {
    let data = kf64();
    let (ftype, show, w, h, off, part1) = parse_uncompressed(&data).unwrap();
    let mut dec = BoolDecoder::new(&data[off..off + part1]);
    let mut state = HeaderState::new();
    let hdr = parse_compressed_header(
        &mut dec, ftype, show, w, h, part1, off, &mut state, w, h,
    )
    .unwrap();
    // Values observed in the oracle stream for this asset.
    assert_eq!(hdr.filter_level, 35);
    assert_eq!(hdr.sharpness, 4);
    assert_eq!(hdr.qindex[0], 34);
    assert_eq!(hdr.num_partitions, 2);
    assert!(!hdr.segment_active);
}

#[test]
fn bool_decoder_reproduces_literal_bytes() {
    // First partition bytes of the asset: at probability 128 the bool
    // decoder must reproduce the underlying bytes MSB-first.
    let data = kf64();
    let part = &data[11..11 + 23];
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
