//! `progressive.jpg`, `restart.jpg`, `progressive_restart.jpg` and
//! `separate_scans.jpg` have the same coefficients as `baseline.jpg`, coded in
//! other ways, so all of them must become the same picture.

use oc_image::{decode, decode_near, encode_jpeg_rgba, image_size, Image};

const BASELINE: &[u8] = include_bytes!("data/baseline.jpg");
const RESTART: &[u8] = include_bytes!("data/restart.jpg");
const PROGRESSIVE: &[u8] = include_bytes!("data/progressive.jpg");

fn mean_difference(a: &Image, b: &Image) -> f64 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let sum: u64 = a.rgba.iter().zip(&b.rgba).map(|(&a, &b)| a.abs_diff(b) as u64).sum();
    sum as f64 / a.rgba.len() as f64
}

#[test]
fn ways_of_coding_give_the_same_picture() {
    let baseline = decode(BASELINE).unwrap();
    assert_eq!((baseline.width, baseline.height), (139, 93));
    for (name, data) in [
        ("restart", RESTART),
        ("progressive", PROGRESSIVE),
        ("progressive_restart", include_bytes!("data/progressive_restart.jpg")),
        ("separate_scans", include_bytes!("data/separate_scans.jpg")),
    ] {
        assert!(decode(data).unwrap().rgba == baseline.rgba, "{name}");
    }
}

#[test]
fn reduced_sizes_are_averages_of_the_full_one() {
    let full = decode(BASELINE).unwrap();
    for (max_dim, size) in [(139, 8), (70, 4), (35, 2), (18, 1)] {
        for data in [BASELINE, PROGRESSIVE] {
            let near = decode_near(data, max_dim).unwrap();
            let (w, h) = ((139usize * size).div_ceil(8), (93usize * size).div_ceil(8));
            assert_eq!((near.width, near.height), (w, h), "{max_dim}");
            // Whole blocks only, away from the padding at the edges.
            let step = 8 / size;
            let mut sum = 0u64;
            let mut count = 0u64;
            for y in 0..h - 1 {
                for x in 0..w - 1 {
                    for c in 0..3 {
                        let mut average = 0u32;
                        for i in 0..step * step {
                            let at = (y * step + i / step) * 139 + x * step + i % step;
                            average += full.rgba[at * 4 + c] as u32;
                        }
                        let average = average / (step * step) as u32;
                        sum += near.pixel(x, y)[c].abs_diff(average as u8) as u64;
                        count += 1;
                    }
                }
            }
            assert!((sum as f64) < 6.0 * count as f64, "1/{step}: {}", sum as f64 / count as f64);
        }
    }
    assert_eq!(image_size(BASELINE).unwrap(), (139, 93));
}


#[test]
fn a_file_that_breaks_off_keeps_its_start() {
    let full = decode(BASELINE).unwrap();
    for data in [BASELINE, RESTART] {
        let half = decode(&data[..data.len() * 3 / 4]).unwrap();
        let rows = 139 * 4 * 24;
        assert!(half.rgba[..rows] == full.rgba[..rows]);
    }
    // The first scans of a progressive file are a blurred picture.
    let blurred = decode(&PROGRESSIVE[..PROGRESSIVE.len() * 3 / 4]).unwrap();
    assert!(mean_difference(&blurred, &full) < 12.0);
}

#[test]
fn restart_markers_limit_damage() {
    let full = decode(RESTART).unwrap();
    let mut data = RESTART.to_vec();
    let at = data.len() / 2;
    data[at..at + 6].fill(0xaa);
    let damaged = decode(&data).unwrap();
    assert!(mean_difference(&damaged, &full) < 6.0);
    // The last rows are far behind the damage.
    let last = 139 * 4 * 8;
    assert!(damaged.rgba[damaged.rgba.len() - last..] == full.rgba[full.rgba.len() - last..]);
}

#[test]
fn damaged_files_do_not_panic() {
    let mut state = 1u32;
    let mut random = |limit: usize| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as usize % limit
    };
    for data in [BASELINE, RESTART, PROGRESSIVE] {
        for round in 0..400 {
            let mut damaged = data.to_vec();
            for _ in 0..1 + round % 4 {
                let at = random(if round % 2 == 0 { 700 } else { damaged.len() });
                damaged[at] = random(256) as u8;
            }
            if round % 5 == 0 {
                damaged.truncate(random(damaged.len()));
            }
            let _ = image_size(&damaged);
            let _ = decode_near(&damaged, [0, 40][round % 2]);
        }
    }
}

#[test]
fn encoded_pictures_come_back() {
    let picture = decode(BASELINE).unwrap();
    let encoded = encode_jpeg_rgba(picture.width, picture.height, &picture.rgba, 95);
    assert!(mean_difference(&decode(&encoded).unwrap(), &picture) < 2.0);
}
