//! HDR images against what another decoder (macOS) makes of the same files.

use oc_heif::decode_with_gain_map;

const PQ: &[u8] = include_bytes!("data/pq.heic");
const HLG: &[u8] = include_bytes!("data/hlg.heic");
const GAIN_MAP: &[u8] = include_bytes!("data/gain_map.heic");

/// Linear light, with 1 for the white of SDR, after the gain map is applied.
fn light(file: &[u8], x: usize, y: usize) -> [f32; 3] {
    let (image, map) = decode_with_gain_map(file).unwrap();
    let map = map.unwrap();
    let at = y * map.height / image.height * map.width + x * map.width / image.width;
    std::array::from_fn(|c| {
        let v = image.pixel(x, y)[c] as f32 / 255.0;
        let sdr = if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        (sdr + map.info.offset_sdr[c]) * map.info.gain(c, map.rgb[at * 3 + c]) - map.info.offset_hdr[c]
    })
}

#[test]
fn light_is_as_bright_as_in_another_decoder() {
    for (name, file) in [("PQ", PQ), ("HLG", HLG), ("gain map", GAIN_MAP)] {
        for (x, y, want) in [
            (200, 60, [0.44, 0.44, 0.44]),
            (500, 60, [2.76, 2.76, 2.76]),
            (600, 60, [3.96, 3.96, 3.96]),
            (200, 240, [0.48, 0.26, 0.12]),
            (200, 400, [0.09, 0.32, 0.46]),
            (500, 400, [0.59, 1.97, 2.87]),
        ] {
            for (a, b) in light(file, x, y).into_iter().zip(want) {
                assert!((a - b).abs() < 0.06 * b + 0.01, "{name} at {x}, {y}: {a} for {b}");
            }
        }
    }
}

#[test]
fn an_sdr_screen_shows_all_steps() {
    for file in [PQ, HLG] {
        let image = oc_heif::decode(file).unwrap();
        let row: Vec<u8> = (0..image.width).map(|x| image.pixel(x, 60)[1]).collect();
        assert!((16..row.len()).step_by(16).all(|x| row[x] >= row[x - 16]));
        // White of SDR, with room above it for what is brighter.
        assert!((215..=240).contains(&row[300]), "{}", row[300]);
        assert!(row[639] >= 254);
    }
}

#[test]
fn other_images_have_no_gain_map() {
    let (_, map) = decode_with_gain_map(include_bytes!("data/thumbnail.heic")).unwrap();
    assert_eq!(map, None);
}

#[test]
fn damaged_files_do_not_panic() {
    let mut state = 1u64;
    let mut random = move |below: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as usize % below
    };
    for file in [PQ, GAIN_MAP] {
        for _ in 0..200 {
            let mut data = file.to_vec();
            for _ in 0..1 + random(4) {
                let at = random(data.len());
                data[at] = random(256) as u8;
            }
            if let Ok((_, Some(map))) = decode_with_gain_map(&data) {
                assert_eq!(map.rgb.len(), map.width * map.height * 3);
            }
        }
    }
}
