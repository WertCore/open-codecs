//! What the text of RFC 6386 leaves open, and what it says in passing. The sums
//! are those of the pictures that libvpx gives.

mod common;
#[path = "common/corner.rs"]
mod corner;

use common::{decode, mix};

const SUMS: &[(&str, u64)] = &[
    ("blocks with tokens for zeros only", 0x1e64_7292_e04f_971b),
    ("no clamping needed", 0x8bed_0f70_ce70_61e2),
    ("quantiser below the range", 0x2a2a_7287_f370_fcc9),
    ("quantiser above the range", 0xdcf8_93e0_a119_1a89),
    ("negative absolute quantiser", 0x7818_7f8c_b13c_3894),
    ("filter level out of the range", 0x27f1_0950_33be_a159),
    ("filter level out of the range, negative delta", 0xbb41_bff4_7180_06b2),
    ("negative absolute filter level", 0xc34e_73dd_de64_d46f),
    ("only some filter deltas updated", 0x12f7_4e31_86eb_d3dc),
    ("golden and altref swapped", 0x0610_c804_7021_f1eb),
    ("last to golden to altref", 0x9f15_255a_0b0b_1e35),
    ("last to altref to golden", 0x9011_7869_308d_d304),
    ("last to both", 0x84b1_520e_3f12_ced7),
    ("map, interframe without segments, same map", 0x0569_5e17_1097_a649),
    ("map, key frame without segments, same map", 0x9701_d95b_59b7_5cad),
    ("map, key and interframe without segments, same map", 0x8fd0_d134_e005_3fd3),
    ("map, key frame without a map, same map", 0xfddb_92b5_031d_192a),
    ("map of an interframe, key frame without segments, same map", 0x6377_c462_b01b_b542),
    ("map, key frame without segments, key frame without a map", 0x634d_baae_3c15_c439),
    ("no map at all", 0x8788_74d9_e2cb_67d0),
    ("map, other size without segments, same map", 0x162d_e6f9_6a69_43af),
    ("map, other size without a map, same map", 0xe767_cca9_f1ff_e116),
];

#[test]
fn corner_cases_give_the_pictures_of_libvpx() {
    let cases = corner::cases();
    assert_eq!(cases.len(), SUMS.len());
    for ((name, packets), expected) in cases.iter().zip(SUMS) {
        for (threads, scalar) in [(1, false), (1, true), (4, false)] {
            let pictures = decode(packets, threads, scalar);
            let hashes = pictures.into_iter().map(|picture| picture.unwrap().2);
            assert_eq!((*name, hashes.fold(1, mix)), *expected, "{threads} {scalar}");
        }
    }
}

#[test]
fn the_reserved_colour_space_is_rejected() {
    let frame = common::Frame {
        color: 2,
        ..common::Frame::new(true, (16, 16))
    };
    let packet = frame.write(&mut common::Random(1));
    let error = "unsupported VP8 feature: reserved colour space 1".to_string();
    assert_eq!(decode(&[packet], 1, false), [Err(error)]);
}
