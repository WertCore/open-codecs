//! Regression clips for rules that are easy to get wrong.
//!
//! The clips were encoded with x265 from synthetic sources. Each expected
//! value is the hash of FFmpeg's decode.
//! `tests/hevc_conformance.ps1` covers far more with the JCT-VC streams.

use oc_hevc::picture::Picture;
use oc_hevc::Decoder;

/// FNV-1a over the visible samples of every picture, in output order.
fn hash(pictures: &[Picture]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for pic in pictures {
        for c in 0..3 {
            let plane = pic.plane(c);
            let width = pic.visible_width >> pic.shift_x(c);
            let height = pic.visible_height >> pic.shift_y(c);
            for row in plane.data.chunks(plane.width).take(height) {
                for &sample in &row[..width] {
                    hash = (hash ^ sample as u64).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    }
    hash
}

fn check(name: &str, pictures: usize, expected: u64) {
    let path = format!("{}/tests/data/{name}.265", env!("CARGO_MANIFEST_DIR"));
    let stream = std::fs::read(path).unwrap();
    let decoded = Decoder::new().decode_annex_b(&stream).unwrap();
    assert_eq!((decoded.len(), hash(&decoded)), (pictures, expected), "{name}: {:#x}", hash(&decoded));
}

/// Strong intra smoothing is for luma only, also in 4:4:4 (8.4.4.2.3).
#[test]
fn smooth_444_chroma() {
    check("intra_444_smooth", 2, 0xd5e7_f0e8_6dee_96d3);
}

/// 32x32 inter blocks use the matrix with matrixId 3 (Table 7-4).
#[test]
fn scaling_list_of_32x32_inter_blocks() {
    check("scaling_32x32_inter", 12, 0x0572_7613_ceac_456d);
}

/// Entry points count from the first row of the slice, not of the picture,
/// and each slice has its own reference lists and filter parameters.
#[test]
fn wavefront_rows_in_several_slices() {
    check("wpp_slices", 8, 0x26c3_22f6_c2fb_3680);
}

/// Inter samples are unavailable for intra prediction (8.4.4.2.2).
#[test]
fn constrained_intra_prediction() {
    check("constrained_intra", 8, 0xc0ee_29ba_26d3_ad77);
}

/// Leading pictures of the first random access point refer to pictures that
/// are not in the stream, and are neither decoded nor output (8.3.3).
#[test]
fn leading_pictures_after_a_random_access() {
    check("cra_start", 4, 0x3e0d_4040_e2bd_781a);
}

#[test]
fn temporal_sub_layers() {
    check("temporal_layers", 8, 0x2eb1_ebe2_5eea_1125);
}

/// Every quarter of an NxN unit keeps its mode below the first split.
#[test]
fn intra_modes_of_deep_transform_trees() {
    check("min_cu16", 3, 0x29c9_6285_d237_b318);
}
