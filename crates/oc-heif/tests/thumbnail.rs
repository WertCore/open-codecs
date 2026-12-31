//! `thumbnail.heic` is a test pattern of 1280x720 pixels as a grid of tiles,
//! turned by a quarter, with a thumbnail.

use oc_heif::{decode, decode_thumbnail};

const FILE: &[u8] = include_bytes!("data/thumbnail.heic");

#[test]
fn a_thumbnail_shows_the_primary_image() {
    let full = decode(FILE).unwrap();
    let thumbnail = decode_thumbnail(FILE, 200).unwrap().expect("a thumbnail");
    assert_eq!((thumbnail.full_width, thumbnail.full_height), (full.width, full.height));
    let small = thumbnail.image;
    assert!(small.width.max(small.height) >= 200 && small.width < full.width);
    let mut difference = 0u64;
    for y in 0..small.height {
        for x in 0..small.width {
            let (fx, fy) = (x * full.width / small.width, y * full.height / small.height);
            for (a, b) in small.pixel(x, y).into_iter().zip(full.pixel(fx, fy)) {
                difference += a.abs_diff(b) as u64;
            }
        }
    }
    let mean = difference / (small.width * small.height * 3) as u64;
    assert!(mean < 16, "{mean}");
}

#[test]
fn only_a_thumbnail_that_is_large_enough_counts() {
    assert_eq!(decode_thumbnail(FILE, 1000).unwrap(), None);
}
