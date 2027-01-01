//! What files in the wild do that a still does not: frames without Huffman
//! tables, two fields in a sample, and damage.

mod support;

use oc_mjpeg::{decode, split_frames, split_samples, Container, Decoder, Error, Picture};
use support::{encode, pattern, segment, FrameSpec, Random};

const YUV420: &[(u8, u8)] = &[(2, 2), (1, 1), (1, 1)];

fn find(data: &[u8], marker: u8) -> usize {
    data.windows(2).position(|pair| pair == [0xFF, marker]).unwrap()
}

/// The image without its segments of this kind.
fn without(mut data: Vec<u8>, marker: u8) -> Vec<u8> {
    while let Some(at) = data.windows(2).position(|pair| pair == [0xFF, marker]) {
        let length = usize::from(u16::from_be_bytes([data[at + 2], data[at + 3]]));
        data.drain(at..at + 2 + length);
    }
    data
}

fn field(height: u16, polarity: Option<u8>, seed: u64) -> Vec<u8> {
    field_of(pattern(24, height, &[(2, 1), (1, 1), (1, 1)], seed), polarity)
}

fn field_of(mut spec: FrameSpec, polarity: Option<u8>) -> Vec<u8> {
    spec.avi1 = polarity.map(|polarity| (polarity, None));
    encode(&spec)
}

fn sample(data: &[u8], container: &Container) -> Picture {
    Decoder::new().decode_sample(data, container).unwrap().expect("a picture")
}

fn tolerant(data: &[u8]) -> oc_mjpeg::Result<Picture> {
    let mut decoder = Decoder::new();
    decoder.tolerate_damage(true);
    decoder.decode(data)
}

#[test]
fn a_frame_without_huffman_tables_means_the_typical_ones() {
    let whole = encode(&pattern(40, 24, YUV420, 1));
    let bare = without(whole.clone(), 0xC4);
    assert!(bare.len() + 400 < whole.len());
    assert_eq!(decode(&bare), decode(&whole));
    // Tables that the stream did state before stay in force, as any do.
    let mut other = pattern(40, 24, YUV420, 1);
    other.dc_tables.swap(0, 1);
    other.ac_tables.swap(0, 1);
    let (whole, bare) = (encode(&other), without(encode(&other), 0xC4));
    assert_ne!(decode(&bare).ok(), decode(&whole).ok());
    let mut decoder = Decoder::new();
    decoder.decode(&whole).unwrap();
    assert_eq!(decoder.decode(&bare), decode(&whole));
}

#[test]
fn two_fields_become_one_picture() {
    for height in [16, 15, 1] {
        for (polarity, second_on_top) in [
            ([Some(1), Some(2)], false),
            ([Some(2), Some(1)], true),
            ([Some(1), Some(1)], false),
            ([None, None], false),
        ] {
            let images = [field(height, polarity[0], 2), field(height, polarity[1], 3)];
            let [first, second] = [decode(&images[0]).unwrap(), decode(&images[1]).unwrap()];
            // The format allows padding between them and at the end.
            let data = [&images[0][..], &[0xFF; 5], &images[1], &[0xFF, 0xFF]].concat();
            let height = 2 * usize::from(height);
            for known in [None, Some(height)] {
                for swapped in [false, true] {
                    let container = Container { height: known, second_field_on_top: swapped };
                    let picture = sample(&data, &container);
                    assert!(picture.interlaced);
                    assert_eq!((picture.width, picture.height), (24, height));
                    let fields = match second_on_top != swapped {
                        false => [&first, &second],
                        true => [&second, &first],
                    };
                    for (n, plane) in picture.planes.iter().enumerate() {
                        assert_eq!(plane.height(), height);
                        for y in 0..height {
                            assert_eq!(plane.row(y), fields[y % 2].planes[n].row(y / 2), "{polarity:?} line {y}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_lone_field_gives_every_line_twice() {
    let one = field(16, Some(1), 4);
    let picture = sample(&one, &Container::default());
    assert_eq!((picture.height, picture.interlaced), (32, true));
    let first = decode(&one).unwrap();
    assert!((0..32).all(|y| picture.planes[1].row(y) == first.planes[1].row(y / 2)));
    // What the container says comes first, whatever the segment says.
    let of = |height| Container { height: Some(height), ..Container::default() };
    assert_eq!(sample(&one, &of(16)), first);
    let plain = field(16, None, 4);
    assert_eq!(sample(&plain, &of(32)).height, 32);
    assert_eq!(sample(&plain, &of(16)).height, 16);
    assert_eq!(sample(&plain, &Container::default()).height, 16);
}

#[test]
fn other_images_in_a_sample_are_no_fields() {
    let picture = field(16, None, 5);
    let of_16 = Container { height: Some(16), ..Container::default() };
    let alone = decode(&picture).unwrap();
    // The container knows that the first one is all.
    assert_eq!(sample(&[&picture[..], &field(16, None, 6)].concat(), &of_16), alone);
    // Another size, or nothing that can be decoded.
    for other in [field(8, None, 6), vec![0xFF, 0xD8, 0xFF, 0x02]] {
        assert_eq!(sample(&[&picture[..], &other].concat(), &Container::default()), alone);
    }
    // A camera that lists the images of the file (CIPA DC-007).
    let mut still = vec![0xFF, 0xD8];
    segment(&mut still, 0xE2, b"MPF\0II*\0");
    still.extend_from_slice(&picture[2..]);
    assert_eq!(sample(&[&still[..], &field(16, None, 6)].concat(), &Container::default()), alone);
}

#[test]
fn the_tables_of_both_fields_serve_the_samples_after() {
    let fields = [field(16, Some(1), 7), field(16, Some(2), 7)];
    let stated = &fields[0][find(&fields[0], 0xDB)..find(&fields[0], 0xC0)];
    let tables = [&[0xFF, 0xD8][..], stated, &[0xFF, 0xD9]].concat();
    let bare = [without(fields[0].clone(), 0xDB), without(fields[1].clone(), 0xDB)].concat();
    let whole = fields.concat();
    let expected = sample(&whole, &Container::default());
    for first in [&tables, &whole] {
        let mut state = Decoder::new();
        state.prepare_sample(first).unwrap();
        let mut decoder = state.prepare_sample(&bare).unwrap().expect("a frame");
        assert_eq!(decoder.decode_sample(&bare, &Container::default()).unwrap().as_ref(), Some(&expected));
    }
    // The tables in front of the fields, in one sample.
    assert_eq!(sample(&[tables, bare].concat(), &Container::default()), expected);
}

#[test]
fn tables_between_the_scans_serve_the_frames_after() {
    let mut spec = pattern(24, 16, YUV420, 8);
    spec.scans = vec![vec![0], vec![1], vec![2]];
    let whole = encode(&spec);
    // The chrominance table comes after the first scan only.
    let quant = find(&whole, 0xDB);
    let length = 2 + usize::from(u16::from_be_bytes([whole[quant + 2], whole[quant + 3]]));
    let chroma = whole[quant + length..quant + 2 * length].to_vec();
    let mut late = whole.clone();
    late.drain(quant + length..quant + 2 * length);
    let second = (0..late.len() - 1).filter(|&at| late[at..at + 2] == [0xFF, 0xDA]).nth(1).unwrap();
    late.splice(second..second, chroma);
    assert_eq!(decode(&late), decode(&whole));
    let bare = without(late.clone(), 0xDB);
    let mut state = Decoder::new();
    state.prepare(&late).unwrap().expect("a frame");
    let mut decoder = state.prepare(&bare).unwrap().expect("a frame");
    assert_eq!(decoder.decode(&bare), decode(&whole));
}

#[test]
fn fields_of_a_stream_stay_together() {
    let [odd, even, whole] = [field(16, Some(1), 9), field(16, Some(2), 10), field(16, Some(0), 11)];
    let stream = [&[0u8; 3][..], &odd, &even, &whole, &odd, &odd, &even, &even, &whole].concat();
    let pair = [&odd[..], &even].concat();
    let expected = [&pair, &whole, &odd, &pair, &even, &whole];
    assert_eq!(split_samples(&stream), expected.map(|sample| &sample[..]));
    assert_eq!(split_frames(&stream).len(), 8);
    assert!(split_samples(&[]).is_empty());
}

#[test]
fn fill_bytes_may_come_before_any_marker() {
    let mut spec = pattern(64, 48, YUV420, 12);
    spec.restart_interval = 2;
    let plain = encode(&spec);
    // B.1.1.2: any marker may be preceded by any number of fill bytes.
    let mut filled = Vec::new();
    for (at, &byte) in plain.iter().enumerate() {
        if byte == 0xFF && plain.get(at + 1).is_some_and(|&next| (0xC0..0xFF).contains(&next)) {
            filled.extend([0xFF; 3]);
        }
        filled.push(byte);
    }
    assert!(filled.len() > plain.len() + 30);
    assert_eq!(decode(&filled[3..]), decode(&plain));
}

/// Where each restart marker is.
fn restarts(data: &[u8]) -> Vec<usize> {
    (0..data.len() - 1).filter(|&at| data[at] == 0xFF && (0xD0..=0xD7).contains(&data[at + 1])).collect()
}

/// The lines of a row of MCUs of 16 by 16, all components.
fn mcu_row(picture: &Picture, row: usize) -> Vec<u8> {
    let lines = |n: usize, size: usize| (row * size..(row + 1) * size).map(move |y| picture.planes[n].row(y));
    lines(0, 16).chain(lines(1, 8)).chain(lines(2, 8)).flatten().copied().collect()
}

#[test]
fn damage_costs_its_restart_interval_only() {
    // 16 MCUs across and 12 down, with an interval for each row.
    let mut spec = pattern(256, 192, YUV420, 13);
    spec.restart_interval = 16;
    let data = encode(&spec);
    let good = decode(&data).unwrap();
    let markers = restarts(&data);
    assert_eq!(markers.len(), 11);
    // The rows of MCUs that are not as they should be.
    let lost = |damaged: &[u8]| -> Vec<usize> {
        let picture = tolerant(damaged).unwrap();
        assert_eq!(decode(damaged), Err(picture.damage.clone().expect("damage")));
        (0..12).filter(|&row| mcu_row(&picture, row) != mcu_row(&good, row)).collect()
    };
    // Bits that are no code, in the third row.
    let mut broken = data.clone();
    broken[markers[1] + 2..markers[1] + 10].copy_from_slice(&[0xFF, 0, 0xFF, 0, 0xFF, 0, 0xFF, 0]);
    assert_eq!(lost(&broken), [2]);
    // One to five rows that are gone with their markers.
    for count in 1..=5 {
        let mut short = data.clone();
        short.drain(markers[2]..markers[2 + count]);
        assert_eq!(lost(&short), (3..3 + count).collect::<Vec<_>>(), "{count}");
    }
    // A row that is there twice.
    let twice = [&data[..markers[4]], &data[markers[3]..]].concat();
    assert!(lost(&twice).is_empty());
    // A marker with a wrong number, whichever it is.
    for number in [0xD0, 0xD4, 0xD5, 0xD7] {
        let mut wrong = data.clone();
        wrong[markers[3] + 1] = number;
        assert!(lost(&wrong).is_empty(), "{number:x}");
    }
    // The end is missing, from the ninth row on.
    assert_eq!(lost(&data[..markers[8] - 20]), [8, 9, 10, 11]);
    // An interval is stated, and no marker is there: nothing is lost.
    spec.restart_interval = 0;
    let none = encode(&spec);
    let scan = find(&none, 0xDA);
    let stated = [&none[..scan], &[0xFF, 0xDD, 0, 4, 0, 16], &none[scan..]].concat();
    assert!(lost(&stated).is_empty());
}

#[test]
fn what_is_lost_is_grey() {
    let data = encode(&pattern(64, 64, &[(1, 1)], 14));
    let picture = tolerant(&data[..data.len() - 60]).unwrap();
    assert_eq!(picture.damage, Some(Error::Truncated("entropy-coded segment")));
    let whole = decode(&data).unwrap();
    assert_eq!(picture.planes[0].row(0), whole.planes[0].row(0));
    assert_eq!(picture.planes[0].row(63)[63], 128);
    // A component whose scan is missing.
    let mut spec = pattern(64, 64, &[(1, 1), (1, 1)], 14);
    spec.scans = vec![vec![0], vec![1]];
    let data = encode(&spec);
    let second = data.windows(2).rposition(|pair| pair == [0xFF, 0xDA]).unwrap();
    let picture = tolerant(&data[..second]).unwrap();
    assert!(picture.damage.is_some());
    assert!(picture.planes[1].data().iter().all(|&sample| sample == 128));
    // Without any sample there is no picture.
    assert!(tolerant(&data[..find(&data, 0xDA)]).is_err());
}

#[test]
fn a_few_bytes_make_no_large_picture() {
    let mut data = encode(&pattern(16, 16, &[(1, 1)], 15));
    let frame = find(&data, 0xC0);
    data[frame + 5..frame + 9].copy_from_slice(&[0x1F, 0xFF, 0x1F, 0xFF]);
    for result in [decode(&data), tolerant(&data)] {
        assert_eq!(result, Err(Error::Truncated("entropy-coded segment")));
    }
}

/// Every kind of damage gives a picture or an error, and both ways of decoding
/// agree on the first problem.
#[test]
fn no_mutation_does_harm() {
    let mut random = Random(99);
    let mut seeds = Vec::new();
    for (sampling, interval) in [(YUV420, 0), (YUV420, 3), (&[(1, 1)][..], 1), (&[(4, 1), (1, 1), (1, 1)][..], 2)] {
        let mut spec = pattern(40, 40, sampling, 16);
        spec.restart_interval = interval;
        seeds.push(encode(&spec));
        spec.scans = (0..sampling.len()).map(|n| vec![n]).collect();
        seeds.push(encode(&spec));
    }
    seeds.push([field(16, Some(1), 17), field(16, Some(2), 18)].concat());
    for round in 0..6000 {
        let mut data = seeds[round % seeds.len()].clone();
        for _ in 0..=random.below(4) {
            let at = random.below(data.len() as u64) as usize;
            match random.below(6) {
                0 => data[at] = random.next() as u8,
                1 => data[at] ^= 1 << random.below(8),
                2 => data[at] = 0xFF,
                3 => data.truncate(at.max(1)),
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
        match (decode(&data), tolerant(&data)) {
            (Ok(strict), Ok(tolerant)) => assert_eq!(strict, tolerant),
            (Err(strict), Ok(tolerant)) => assert_eq!(Some(strict), tolerant.damage),
            (Err(_), Err(_)) => {}
            (Ok(_), Err(error)) => panic!("only tolerant: {error}"),
        }
        let mut decoder = Decoder::new();
        decoder.tolerate_damage(true);
        for unit in split_samples(&data) {
            let _ = decoder.prepare_sample(unit);
            let _ = decoder.decode_sample(unit, &Container::default());
        }
    }
}
