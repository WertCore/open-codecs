//! JPEG-LS (ITU-T T.87). The frames come from an encoder in `support`, whose
//! frames FFmpeg decodes to the same samples where it knows the feature. The
//! compliance images of T.87 are checked by `tests/mjpeg_conformance.ps1`.

mod support;

use oc_mjpeg::{decode, probe, split_frames, Colour, Decoder, Error, Picture, Process};
use support::jpegls::{encode, Component, Spec};
use support::{segment, Random};

/// A picture with flat, smooth and wild parts.
fn spec(width: usize, height: usize, precision: u8, sampling: &[(u8, u8)], seed: u64) -> Spec {
    let mut random = Random(seed);
    let largest = (1u32 << precision) - 1;
    let most = |f: fn(&(u8, u8)) -> u8| usize::from(sampling.iter().map(f).max().unwrap());
    let (across, down) = (most(|s| s.0), most(|s| s.1));
    let components = sampling.iter().map(|&(h, v)| {
        let size = ((width * usize::from(h)).div_ceil(across), (height * usize::from(v)).div_ceil(down));
        let mut line = |y: usize| -> Vec<u16> {
            let mut sample = |x: usize| match (x / 11 + y / 6) % 5 {
                0 | 1 => largest / 3,
                2 => (x as u32 * 2 + y as u32) & largest,
                3 => (largest / 2 + random.below(3) as u32) & largest,
                _ => random.next() as u32 & largest,
            };
            (0..size.0).map(|x| sample(x) as u16).collect()
        };
        Component { sampling: (h, v), width: size.0, lines: (0..size.1).map(&mut line).collect() }
    });
    Spec {
        width,
        height,
        precision,
        near: 0,
        interleaving: 0,
        presets: None,
        restart_interval: 0,
        shift: 0,
        components: components.collect(),
    }
}

fn samples(picture: &Picture, n: usize, y: usize) -> Vec<u16> {
    let plane = &picture.planes[n];
    match plane.bits() {
        0..=8 => plane.row(y).iter().map(|&sample| sample.into()).collect(),
        _ => plane.wide_row(y).to_vec(),
    }
}

fn check(spec: &Spec) {
    let picture = decode(&encode(spec, &[], 0)).unwrap();
    assert_eq!((picture.process, picture.precision), (Process::JpegLs, spec.precision));
    assert_eq!(picture.planes.len(), spec.components.len());
    for (n, component) in spec.components.iter().enumerate() {
        assert_eq!((picture.planes[n].width(), picture.planes[n].height()), (component.width, component.lines.len()));
        for (y, line) in component.lines.iter().enumerate() {
            for (x, (&sample, &expected)) in samples(&picture, n, y).iter().zip(line).enumerate() {
                let expected = expected >> spec.shift << spec.shift;
                let error = (i32::from(sample) - i32::from(expected)).abs();
                assert!(
                    error <= spec.near << spec.shift,
                    "{n}: {x}, {y}: {sample} for {expected}, {} bits, near {}, kind {}, shift {}, interval {}",
                    spec.precision,
                    spec.near,
                    spec.interleaving,
                    spec.shift,
                    spec.restart_interval
                );
            }
        }
    }
}

#[test]
fn every_kind_of_scan_gives_back_the_samples() {
    let samplings: [&[(u8, u8)]; 4] = [&[(1, 1)], &[(1, 1); 3], &[(1, 1); 4], &[(1, 4), (1, 1), (2, 2)]];
    let mut case = 0;
    for precision in 2..=16 {
        for near in [0, 1, 3, 40] {
            for sampling in samplings {
                for interleaving in 0..3 {
                    let one = sampling.len() == 1;
                    let fits = near <= ((1 << precision) - 1) / 2;
                    if (one && interleaving != 0) || (interleaving == 2 && sampling[0].1 == 4) || !fits {
                        continue;
                    }
                    case += 1;
                    let mut spec = spec(31 + case % 23, 17 + case % 11, precision, sampling, case as u64);
                    spec.near = near;
                    spec.interleaving = interleaving;
                    spec.restart_interval = [0, 0, 1, 2, 3, 4][case % 6];
                    if case % 7 == 0 && precision > 2 {
                        spec.shift = 1;
                    }
                    check(&spec);
                }
            }
        }
    }
    assert!(case > 400);
}

#[test]
fn parameters_can_be_stated() {
    let mut spec = spec(64, 40, 8, &[(1, 1)], 3);
    for line in &mut spec.components[0].lines {
        line.iter_mut().for_each(|sample| *sample %= 201);
    }
    for (near, presets) in [
        (0, [200, 0, 0, 0, 0]),
        (0, [200, 9, 9, 9, 31]),
        (3, [200, 9, 20, 200, 3]),
        (0, [0, 1, 1, 1, 255]),
        (100, [200, 0, 0, 0, 100]),
    ] {
        spec.near = near;
        spec.presets = Some(presets);
        check(&spec);
    }
    for presets in [[300, 0, 0, 0, 0], [0, 9, 8, 0, 0], [0, 0, 0, 0, 2], [0, 0, 0, 0, 256], [100, 120, 0, 0, 0]] {
        spec.near = 0;
        spec.presets = Some(presets);
        assert!(matches!(decode(&encode(&spec, &[], 0)), Err(Error::Malformed(_))), "{presets:?}");
    }
}

#[test]
fn a_flat_picture_is_a_few_bytes() {
    let mut spec = spec(3000, 2000, 8, &[(1, 1)], 1);
    for line in &mut spec.components[0].lines {
        line.fill(0);
    }
    assert!(encode(&spec, &[], 0).len() < 1000);
    check(&spec);
}

#[test]
fn the_size_can_come_from_other_segments() {
    let spec = spec(40, 30, 8, &[(1, 1)], 8);
    let whole = encode(&spec, &[], 0);
    let header = whole.windows(2).position(|pair| pair == [0xFF, 0xF7]).unwrap();
    for bytes in 2..=4 {
        let mut sizes = vec![4, bytes as u8];
        sizes.extend(&30u32.to_be_bytes()[4 - bytes..]);
        sizes.extend(&40u32.to_be_bytes()[4 - bytes..]);
        let mut lse = Vec::new();
        segment(&mut lse, 0xF8, &sizes);
        let mut data = encode(&spec, &lse, 0);
        data[lse.len() + header + 5..lse.len() + header + 9].fill(0);
        assert_eq!(decode(&data), decode(&whole));
        assert_eq!((probe(&data).unwrap().width, probe(&data).unwrap().height), (40, 30));
        // The height alone, after the scan, here or in a DNL segment.
        let end = whole.len() - 2;
        let mut dnl = Vec::new();
        segment(&mut dnl, 0xDC, &30u32.to_be_bytes()[4 - bytes..]);
        for after in [&lse, &dnl] {
            let mut data = [&whole[..end], after, &whole[end..]].concat();
            data[header + 5..header + 7].fill(0);
            assert_eq!(decode(&data), decode(&whole));
            assert_eq!(probe(&data).unwrap().height, 30);
        }
    }
    let mut data = whole.clone();
    data[header + 7..header + 9].fill(0);
    assert_eq!(decode(&data), Err(Error::Malformed("frame width is zero")));
}

#[test]
fn samples_can_stand_for_table_entries() {
    let mut spec = spec(33, 20, 4, &[(1, 1)], 9);
    let table = |width: usize, from: usize, to: usize| -> Vec<u8> {
        (from * width..to * width).map(|n| (n * 37 + n / 16) as u8).collect()
    };
    for width in 1..=3 {
        let mut lse = Vec::new();
        segment(&mut lse, 0xF8, &[&[2, 7, width as u8][..], &table(width, 0, 10)].concat());
        segment(&mut lse, 0xF8, &[&[3, 7, width as u8][..], &table(width, 10, 16)].concat());
        let picture = decode(&encode(&spec, &lse, 7)).unwrap();
        let (planes, bits, colour) = [(1, 8, Colour::Grey), (1, 16, Colour::Grey), (3, 8, Colour::Rgb)][width - 1];
        assert_eq!((picture.planes.len(), picture.precision, picture.colour), (planes, bits, colour));
        assert_eq!(picture.sampling.len(), planes);
        let whole = table(width, 0, 16);
        for (y, line) in spec.components[0].lines.iter().enumerate() {
            for (x, &index) in line.iter().enumerate() {
                let entry = &whole[usize::from(index) * width..][..width];
                let got: Vec<u16> = (0..planes).map(|n| samples(&picture, n, y)[x]).collect();
                match width {
                    2 => assert_eq!(got, [u16::from_be_bytes([entry[0], entry[1]])]),
                    _ => assert_eq!(got, entry.iter().map(|&byte| u16::from(byte)).collect::<Vec<_>>()),
                }
            }
        }
        // Tables can come in an image of their own (C.4).
        let mut decoder = Decoder::new();
        let tables = [&[0xFF, 0xD8][..], &lse, &[0xFF, 0xD9]].concat();
        assert!(decoder.prepare(&tables).unwrap().is_none());
        assert_eq!(decoder.decode(&encode(&spec, &[], 7)).unwrap(), picture);
    }
    let error = Error::Malformed("scan uses a JPEG-LS mapping table that is not defined");
    assert_eq!(decode(&encode(&spec, &[], 7)), Err(error));
    let mut lse = Vec::new();
    segment(&mut lse, 0xF8, &[&[2, 7, 1][..], &table(1, 0, 10)].concat());
    assert_eq!(decode(&encode(&spec, &lse, 7)), Err(Error::Malformed("JPEG-LS sample beyond its mapping table")));
    spec.components.push(spec.components[0].clone());
}

#[test]
fn colours_are_red_green_and_blue_unless_something_says_otherwise() {
    let spec = spec(16, 16, 8, &[(1, 1); 3], 2);
    let colour = |marker: u8, payload: &[u8]| {
        let mut segments = Vec::new();
        segment(&mut segments, marker, payload);
        decode(&encode(&spec, &segments, 0)).unwrap().colour
    };
    assert_eq!(colour(0xFE, b"comment"), Colour::Rgb);
    assert_eq!(colour(0xE0, b"JFIF\0\x01\x02\x00\x00\x01\x00\x01\x00\x00"), Colour::YCbCr);
    // The transforms of HP's programs.
    assert_eq!(colour(0xE8, b"mrfx\0"), Colour::Rgb);
    assert_eq!(colour(0xE8, b"mrfx\x01"), Colour::Unknown);
}

#[test]
fn damage_is_kept_to_its_restart_interval() {
    let mut spec = spec(60, 48, 8, &[(1, 1); 3], 4);
    spec.interleaving = 2;
    spec.restart_interval = 8;
    let data = encode(&spec, &[], 0);
    let good = decode(&data).unwrap();
    let markers: Vec<usize> =
        (0..data.len() - 1).filter(|&at| data[at] == 0xFF && (0xD0..=0xD7).contains(&data[at + 1])).collect();
    assert_eq!(markers.len(), 5);
    // The interval with the lines 16 to 23 is cut short.
    let cut = [&data[..markers[1] + 10], &data[markers[2]..]].concat();
    assert_eq!(decode(&cut), Err(Error::Truncated("entropy-coded segment")));
    let mut decoder = Decoder::new();
    decoder.tolerate_damage(true);
    let picture = decoder.decode(&cut).unwrap();
    assert!(picture.damage.is_some());
    for n in 0..3 {
        for y in (0..16).chain(24..48) {
            assert_eq!(picture.planes[n].row(y), good.planes[n].row(y), "{y}");
        }
        assert!(picture.planes[n].row(23).iter().all(|&sample| sample == 128));
    }
}

#[test]
fn no_mutation_does_harm() {
    let mut random = Random(17);
    let mut seeds = Vec::new();
    for interleaving in 0..3 {
        let mut spec = spec(37, 29, 8, &[(1, 1); 3], 5);
        spec.interleaving = interleaving;
        spec.near = interleaving.into();
        spec.restart_interval = [0, 5, 0][usize::from(interleaving)];
        let mut lse = Vec::new();
        segment(&mut lse, 0xF8, &[&[2, 1, 1][..], &[7; 256]].concat());
        seeds.push(encode(&spec, &lse, interleaving % 2));
    }
    for round in 0..6000 {
        let mut data = seeds[round % seeds.len()].clone();
        for _ in 0..=random.below(3) {
            // Half of them in the headers.
            let limit = [data.len() as u64, 360][random.below(2) as usize];
            let at = random.below(limit.min(data.len() as u64)) as usize;
            match random.below(4) {
                0 => data[at] = 0xFF,
                1 => data.truncate(at.max(2)),
                _ => data[at] = random.next() as u8,
            }
        }
        let mut decoder = Decoder::new();
        decoder.tolerate_damage(true);
        match (decode(&data), decoder.decode(&data)) {
            (Ok(strict), tolerant) => assert_eq!(Ok(strict), tolerant),
            (Err(strict), Ok(tolerant)) => assert_eq!(Some(strict), tolerant.damage),
            (Err(_), Err(_)) => {}
        }
        let _ = (split_frames(&data).len(), probe(&data));
    }
}
