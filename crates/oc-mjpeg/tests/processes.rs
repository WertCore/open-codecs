//! The processes beyond sequential Huffman coding of 8-bit samples. The
//! frames in `tests/processes` were written by cjpeg and jpegtran of
//! libjpeg-turbo 3.2.1 from a picture that [`source`] gives. jpegtran codes
//! the same coefficients in another way, so that all of its frames have the
//! samples of `baseline.jpg`; and lossless frames have those of the source,
//! like the two of JPEG-LS, which FFmpeg 9.1 wrote, and the two of SOF11, which
//! are from the encoder in the tests of `src/lossless.rs`.

mod support;

use oc_mjpeg::{decode, probe, split_frames, Colour, Decoder, Error, Picture, Process};
use support::{encode, pattern, segment, Random};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/processes/{name}.jpg", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|error| panic!("read {path}: {error}"))
}

fn planar(picture: &Picture) -> Vec<u8> {
    picture.planes.iter().flat_map(|plane| plane.to_packed()).collect()
}

/// Component `c` of the picture at `x`, `y`, for samples up to `largest`.
fn source(x: usize, y: usize, c: usize, largest: usize) -> u16 {
    let value = ((x * (5 + c) + y * 3) ^ ((x * y * (c + 1)) >> 3)) & 0xFFFF;
    ((value * if largest >= 255 { largest / 255 } else { 1 }) & largest) as u16
}

const WITH_THE_COEFFICIENTS_OF_BASELINE: [(&str, Process, bool); 6] = [
    ("progressive", Process::Progressive, false),
    ("progressive_restart", Process::Progressive, false),
    ("arithmetic", Process::ExtendedSequential, true),
    ("arithmetic_restart", Process::ExtendedSequential, true),
    ("arithmetic_progressive", Process::Progressive, true),
    ("arithmetic_progressive_restart", Process::Progressive, true),
];

const LOSSLESS: [(&str, u8, u32); 9] = [
    ("lossless_1_8", 8, 0),
    ("lossless_2_16", 16, 0),
    ("lossless_3_2", 2, 0),
    ("lossless_4_12", 12, 0),
    ("lossless_5_5", 5, 0),
    ("lossless_6_10", 10, 0),
    ("lossless_7_8", 8, 2),
    ("lossless_arithmetic_8", 8, 0),
    ("lossless_arithmetic_16", 16, 0),
];

#[test]
fn every_way_to_code_the_same_coefficients_gives_the_same_samples() {
    let expected = planar(&decode(&fixture("baseline")).unwrap());
    for (name, process, arithmetic) in WITH_THE_COEFFICIENTS_OF_BASELINE {
        let picture = decode(&fixture(name)).unwrap();
        assert_eq!((picture.process, picture.arithmetic), (process, arithmetic), "{name}");
        assert_eq!(planar(&picture), expected, "{name}");
    }
}

#[test]
fn twelve_bit_samples_take_two_bytes() {
    let sequential = decode(&fixture("sequential_12")).unwrap();
    assert_eq!((sequential.precision, sequential.process), (12, Process::ExtendedSequential));
    let luma = &sequential.planes[0];
    assert_eq!((luma.bits(), luma.data().len(), luma.to_packed().len()), (12, 0, 2 * 37 * 26));
    assert!(luma.wide_data().iter().any(|&sample| sample > 2048));
    // Quality 90 is not far from the source, whose luma is BT.601.
    for y in 0..26 {
        for x in 0..37 {
            let [r, g, b] = [0, 1, 2].map(|c| f64::from(source(x, y, c, 4095)));
            let expected = 0.299 * r + 0.587 * g + 0.114 * b;
            assert!((f64::from(luma.wide_row(y)[x]) - expected).abs() < 600.0, "{x}, {y}");
        }
    }
    for name in ["progressive_12", "arithmetic_12", "arithmetic_progressive_12"] {
        assert_eq!(planar(&decode(&fixture(name)).unwrap()), planar(&sequential), "{name}");
    }
}

#[test]
fn lossless_frames_have_the_samples_of_the_source() {
    for (name, bits, transform) in LOSSLESS {
        let picture = decode(&fixture(name)).unwrap();
        assert_eq!((picture.process, picture.precision, picture.colour), (Process::Lossless, bits, Colour::Rgb));
        for (c, plane) in picture.planes.iter().enumerate() {
            for y in 0..26 {
                for x in 0..37 {
                    let sample = match bits {
                        0..=8 => plane.row(y)[x].into(),
                        _ => plane.wide_row(y)[x],
                    };
                    let expected = source(x, y, c, (1 << bits) - 1) >> transform << transform;
                    assert_eq!(sample, expected, "{name}: {x}, {y}, {c}");
                }
            }
        }
    }
}

#[test]
fn jpeg_ls_frames_have_the_samples_of_the_source() {
    for (name, bits, components) in [("jpegls_8", 8, 3), ("jpegls_16", 16, 1)] {
        let picture = decode(&fixture(name)).unwrap();
        assert_eq!((picture.process, picture.precision, picture.planes.len()), (Process::JpegLs, bits, components));
        for (c, plane) in picture.planes.iter().enumerate() {
            for (x, y) in (0..26).flat_map(|y| (0..37).map(move |x| (x, y))) {
                let sample = if bits == 8 { plane.row(y)[x].into() } else { plane.wide_row(y)[x] };
                assert_eq!(sample, source(x, y, c, (1 << bits) - 1), "{name}: {x}, {y}, {c}");
            }
        }
    }
}

#[test]
fn the_components_are_named() {
    let colour = |name| probe(&fixture(name)).unwrap().colour;
    assert_eq!((colour("baseline"), colour("rgb")), (Colour::YCbCr, Colour::Rgb));
    let four = [(1, 1); 4];
    for (sampling, adobe, jfif, colour) in [
        (&four[..1], None, false, Colour::Grey),
        (&four[..2], None, false, Colour::Unknown),
        (&four[..3], None, false, Colour::YCbCr),
        (&four[..3], Some(0), false, Colour::Rgb),
        (&four[..3], Some(0), true, Colour::YCbCr),
        (&four[..3], Some(1), false, Colour::YCbCr),
        (&four, None, false, Colour::Cmyk),
        (&four, Some(0), false, Colour::Cmyk),
        (&four, Some(2), false, Colour::Ycck),
    ] {
        let mut spec = pattern(24, 16, sampling, 5);
        spec.adobe = adobe;
        spec.jfif = jfif.then_some((1, 1));
        let data = encode(&spec);
        let picture = decode(&data).unwrap();
        assert_eq!((picture.colour, picture.planes.len()), (colour, sampling.len()));
        assert_eq!(probe(&data).unwrap().colour, colour);
    }
}

fn find(data: &[u8], marker: u8) -> usize {
    data.windows(2).position(|pair| pair == [0xFF, marker]).unwrap()
}

#[test]
fn the_number_of_lines_can_come_after_the_first_scan() {
    for scans in [vec![vec![0, 1, 2]], vec![vec![0], vec![1], vec![2]]] {
        let mut spec = pattern(40, 27, &[(2, 2), (1, 1), (1, 1)], 6);
        spec.scans = scans;
        let whole = encode(&spec);
        let frame = find(&whole, 0xC0);
        let first = find(&whole, 0xDA);
        let end = (first + 2..whole.len()).find(|&at| whole[at] == 0xFF && whole[at + 1] >= 0xD8).unwrap();
        let mut lines = Vec::new();
        segment(&mut lines, 0xDC, &27u16.to_be_bytes());
        let mut data = [&whole[..end], &lines, &whole[end..]].concat();
        // B.2.5: it can also state again what is known.
        assert_eq!(decode(&data), decode(&whole));
        data[frame + 5..frame + 7].fill(0);
        assert_eq!(decode(&data), decode(&whole));
        assert_eq!(probe(&data).unwrap().height, 27);
        let mut state = Decoder::new();
        assert!(state.prepare(&data).unwrap().is_some());
        // Without it nobody knows.
        let mut missing = whole.clone();
        missing[frame + 5..frame + 7].fill(0);
        let error = Error::Malformed("frame height is zero, and no DNL segment has it");
        assert_eq!((decode(&missing), probe(&missing)), (Err(error.clone()), Err(error)));
    }
}

/// The header's number is the one that counts, as for djpeg and FFmpeg.
#[test]
fn a_second_number_of_lines_changes_nothing() {
    for height in [1, 27] {
        let mut spec = pattern(40, 27, &[(2, 2), (1, 1), (1, 1)], 6);
        spec.height = height;
        let whole = encode(&spec);
        for lines in [1u16, 26, 28, 0xFFFF] {
            let mut segments = Vec::new();
            segment(&mut segments, 0xDC, &lines.to_be_bytes());
            let data = [&whole[..whole.len() - 2], &segments, &[0xFF, 0xD9]].concat();
            assert_eq!(decode(&data), decode(&whole), "{height}, {lines}");
            assert_eq!(probe(&data).unwrap().height, u32::from(height));
        }
    }
}

#[test]
fn quantization_steps_can_have_sixteen_bits() {
    let mut spec = pattern(24, 16, &[(1, 1)], 7);
    let narrow = encode(&spec);
    let table = find(&narrow, 0xDB);
    let wide = |factor: u16| {
        let mut steps = vec![0x10];
        steps.extend(narrow[table + 5..table + 69].iter().flat_map(|&step| (u16::from(step) * factor).to_be_bytes()));
        let mut data = narrow[..table].to_vec();
        segment(&mut data, 0xDB, &steps);
        data.extend_from_slice(&narrow[table + 69..]);
        data
    };
    assert_eq!(decode(&wide(1)), decode(&narrow));
    // A step above 255, and the coefficients so much smaller.
    for block in &mut spec.coefficients[0] {
        block[0] = block[0] / 32 * 32;
        block[1..].fill(0);
    }
    let expected = decode(&encode(&spec)).unwrap();
    for block in &mut spec.coefficients[0] {
        block[0] /= 32;
    }
    let coarse = encode(&spec);
    let mut data = wide(32);
    let scan = (find(&data, 0xDA), find(&coarse, 0xDA));
    data.truncate(scan.0);
    data.extend_from_slice(&coarse[scan.1..]);
    assert_eq!(planar(&decode(&data).unwrap()), planar(&expected));
}

#[test]
fn progressive_scans_come_in_their_order() {
    let data = fixture("progressive");
    let scans: Vec<usize> = (0..data.len() - 1).filter(|&at| data[at..at + 2] == [0xFF, 0xDA]).collect();
    // The first scan has the DC coefficients of every component.
    let without_dc = [&data[..scans[0]], &data[scans[1]..]].concat();
    let error = Error::Malformed("progressive scan of AC coefficients before the DC ones");
    assert_eq!(decode(&without_dc), Err(error));
    // The same scan again, and a bit that leaves one out.
    let again = [&data[..scans[1]], &data[scans[0]..]].concat();
    assert_eq!(decode(&again), Err(Error::Malformed("progressive scan out of order")));
    let bits = |at: usize| at + 2 + usize::from(data[at + 3]) - 1;
    let refinement = scans.iter().copied().find(|&at| data[bits(at)] >> 4 != 0).unwrap();
    let mut wrong = data.clone();
    wrong[bits(refinement)] = 0x31;
    assert_eq!(decode(&wrong), Err(Error::Malformed("progressive scan out of order")));
}

/// What was lost of one scan does not take the others with it.
#[test]
fn damage_to_a_progressive_frame_leaves_what_the_other_scans_have() {
    let data = fixture("progressive_restart");
    let good = decode(&data).unwrap();
    let scans: Vec<usize> = (0..data.len() - 1).filter(|&at| data[at..at + 2] == [0xFF, 0xDA]).collect();
    assert!(scans.len() > 5);
    for &end in &scans[3..] {
        // The end of a file that was cut off.
        let mut decoder = Decoder::new();
        decoder.tolerate_damage(true);
        let picture = decoder.decode(&data[..end - 3]).unwrap();
        let differs = |n: usize| -> u64 {
            let (ours, theirs) = (picture.planes[n].to_packed(), good.planes[n].to_packed());
            ours.iter().zip(&theirs).map(|(a, b)| u64::from(a.abs_diff(*b))).sum::<u64>() / ours.len() as u64
        };
        assert!(differs(0) < 40 && differs(1) < 40 && differs(2) < 40, "{}", differs(0));
    }
}

#[test]
fn no_mutation_does_harm() {
    let names = WITH_THE_COEFFICIENTS_OF_BASELINE.map(|(name, ..)| name);
    let names = names.iter().chain(&["sequential_12", "progressive_12", "arithmetic_progressive_12", "rgb"]);
    let seeds: Vec<_> = names.copied().chain(LOSSLESS.map(|(name, ..)| name)).map(fixture).collect();
    let mut random = Random(31);
    for round in 0..8000 {
        let mut data = seeds[round % seeds.len()].clone();
        for _ in 0..=random.below(4) {
            let at = random.below(data.len() as u64) as usize;
            match random.below(6) {
                0 => data[at] = random.next() as u8,
                1 => data[at] ^= 1 << random.below(8),
                2 => data[at] = 0xFF,
                3 if random.below(4) == 0 => data.truncate(at.max(1)),
                4 => {
                    let end = (at + random.below(40) as usize).min(data.len() - 1).max(at);
                    data.drain(at..end);
                }
                _ => {
                    let from = random.below(data.len() as u64) as usize;
                    let piece = data[from..(from + 30).min(data.len())].to_vec();
                    data.splice(at..at, piece);
                }
            }
        }
        let mut decoder = Decoder::new();
        decoder.tolerate_damage(true);
        match (decode(&data), decoder.decode(&data)) {
            (Ok(strict), Ok(tolerant)) => assert_eq!(strict, tolerant),
            (Err(strict), Ok(tolerant)) => assert_eq!(Some(strict), tolerant.damage),
            (Err(_), Err(_)) => {}
            (Ok(_), Err(error)) => panic!("only tolerant: {error}"),
        }
        let _ = (split_frames(&data).len(), probe(&data));
    }
}

/// A field as QuickTime's Motion JPEG B has it, from an ordinary image.
fn motion_b(image: &[u8], last: bool) -> Vec<u8> {
    let mut out = vec![0; 40];
    let mut numbers = [0u32, u32::from_be_bytes(*b"mjpg"), 0, 0, 0, 0, 0, 0, 0, 0];
    for (slot, marker) in [(5, 0xDB), (6, 0xC4), (7, 0xC0), (8, 0xDA)] {
        // Several segments of one kind are one here.
        let mut payload = Vec::new();
        let mut at = 2;
        while image[at + 1] != 0xDA || marker == 0xDA {
            let length = usize::from(u16::from_be_bytes([image[at + 2], image[at + 3]]));
            if image[at + 1] == marker {
                payload.extend_from_slice(&image[at + 4..at + 2 + length]);
            }
            at += 2 + length;
            if image[at - length - 1] == 0xDA {
                break;
            }
        }
        numbers[slot] = out.len() as u32;
        out.extend((payload.len() as u16 + 2).to_be_bytes());
        out.extend(payload);
    }
    numbers[9] = out.len() as u32;
    let scan = find(image, 0xDA);
    let mut at = scan + 2 + usize::from(u16::from_be_bytes([image[scan + 2], image[scan + 3]]));
    while image[at..at + 2] != [0xFF, 0xD9] {
        out.push(image[at]);
        at += if image[at] == 0xFF { 2 } else { 1 };
    }
    numbers[2] = out.len() as u32;
    out.resize(out.len().next_multiple_of(16), 0);
    numbers[3] = out.len() as u32;
    numbers[4] = if last { 0 } else { out.len() as u32 };
    for (bytes, number) in out.chunks_exact_mut(4).zip(numbers) {
        bytes.copy_from_slice(&number.to_be_bytes());
    }
    out
}

#[test]
fn motion_jpeg_b_is_an_image_without_markers() {
    let images = [1, 2].map(|seed| {
        let mut spec = pattern(40, 24, &[(2, 1), (1, 1), (1, 1)], seed);
        spec.jfif = None;
        encode(&spec)
    });
    let sample = [motion_b(&images[0], false), motion_b(&images[1], true)].concat();
    assert!(oc_mjpeg::is_motion_jpeg_b(&sample) && !oc_mjpeg::is_motion_jpeg_b(&images[0]));
    let converted = oc_mjpeg::from_motion_jpeg_b(&sample).unwrap();
    let fields = split_frames(&converted);
    assert_eq!(fields.len(), 2);
    for (field, image) in fields.iter().zip(&images) {
        assert_eq!(decode(field), decode(image));
    }
    // Damage is an error, or an image that the decoder looks at.
    let mut random = Random(5);
    for _ in 0..3000 {
        let mut damaged = sample.clone();
        for _ in 0..3 {
            let limit = [40, sample.len() as u64][random.below(2) as usize];
            let at = random.below(limit) as usize;
            damaged[at] = random.next() as u8;
        }
        damaged.truncate(sample.len() - random.below(3) as usize * 50);
        if let Ok(converted) = oc_mjpeg::from_motion_jpeg_b(&damaged) {
            assert!(converted.len() <= 4 * sample.len());
            let _ = Decoder::new().decode_sample(&converted, &oc_mjpeg::Container::default());
        }
    }
}
