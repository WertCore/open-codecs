//! Whole streams, written by the tests themselves.

mod writer;

use oc_dts::stream::Units;
use oc_dts::{Decoder, Error, Options, Profile, Samples};
use writer::{core_frame, lossless_substream, xll_frame, CoreChannel, Random, Start};

/// Five channels and LFE.
fn core_stream(seed: u32, frames: usize) -> Vec<u8> {
    let mut random = Random(seed);
    (0..frames)
        .flat_map(|_| {
            let channels: Vec<_> = (0..5)
                .map(|_| CoreChannel::noise(&mut random, 90))
                .collect();
            core_frame(
                9,
                &channels,
                &std::array::from_fn(|_| random.range(-100, 100)),
            )
        })
        .collect()
}

fn decode_all(data: &[u8], options: Options) -> Vec<Samples> {
    let mut decoder = Decoder::with_options(options);
    Units::new(data)
        .map(|unit| decoder.decode_frame(unit).unwrap().samples)
        .collect()
}

#[test]
fn a_surround_core_decodes_in_all_word_forms() {
    let data = core_stream(1, 4);
    let first = Units::new(&data).next().unwrap();
    let frame = Decoder::new().decode_frame(first).unwrap();
    assert_eq!(frame.profile, Profile::Core);
    assert_eq!((frame.sample_rate, frame.channels), (48000, 6));
    assert_eq!((frame.len(), frame.channel_mask), (512, 0x60f));
    assert_eq!(frame.dropped, None);

    let want = decode_all(&data, Options::default());
    assert_eq!(want.len(), 4);
    let swapped: Vec<u8> = data.chunks(2).flat_map(|w| [w[1], w[0]]).collect();
    assert_eq!(decode_all(&swapped, Options::default()), want);

    // Fourteen payload bits a word, sign extended; every frame starts a word.
    let mut packed = Vec::new();
    for unit in Units::new(&data) {
        let bits: Vec<u16> = unit
            .iter()
            .flat_map(|byte| (0..8).rev().map(move |bit| (byte >> bit & 1) as u16))
            .collect();
        for word in bits.chunks(14) {
            let value = (0..14).fold(0, |v, k| v << 1 | word.get(k).unwrap_or(&0));
            packed.push((((value << 2) as i16) >> 2) as u16);
        }
    }
    let big: Vec<u8> = packed.iter().flat_map(|w| w.to_be_bytes()).collect();
    let little: Vec<u8> = packed.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(decode_all(&big, Options::default()), want);
    assert_eq!(decode_all(&little, Options::default()), want);
}

#[test]
fn float_and_integer_output_agree() {
    let data = core_stream(7, 6);
    let float = decode_all(&data, Options::default());
    let fixed = decode_all(
        &data,
        Options {
            fixed_point: true,
            ..Options::default()
        },
    );
    let mut peak = 0f32;
    for (float, fixed) in float.iter().zip(&fixed) {
        let (Samples::F32(float), Samples::I32(fixed)) = (float, fixed) else {
            panic!("sample formats");
        };
        for (float, fixed) in float.iter().zip(fixed) {
            peak = peak.max(float.abs());
            assert!((float * 8_388_608.0 - *fixed as f32).abs() < 64.0);
        }
    }
    assert!(peak > 0.05);
}

#[test]
fn damage_between_frames_is_skipped() {
    let data = core_stream(3, 3);
    let size = Units::new(&data).next().unwrap().len();
    let mut broken = vec![0x7f, 0xfe, 0x80, 0x01, 1, 2, 3];
    broken.extend(&data[..size]);
    broken.extend([0x64, 0x58, 0x20, 0x25, 0xff, 0]);
    broken.extend(&data[size..]);
    assert_eq!(Units::new(&broken).count(), 3);
}

fn tones(channels: usize, length: usize, bits: u32) -> Vec<Vec<i32>> {
    let peak = ((1i64 << (bits - 1)) - 1) as f64;
    let tone = |step: f64| move |n: usize| ((n as f64 * step).sin() * peak) as i32;
    (1..=channels)
        .map(|ch| (0..length).map(tone(0.03 * ch as f64)).collect())
        .collect()
}

fn interleave(planes: &[Vec<i32>], order: &[usize]) -> Samples {
    let row = |n: usize| order.iter().map(move |&ch| planes[ch][n]);
    Samples::I32((0..planes[0].len()).flat_map(row).collect())
}

const AT_ONCE: Option<Start> = Some(Start {
    buffer: 0,
    delay: 0,
});

#[test]
fn lossless_frames_return_the_source() {
    // C, L, R, Ls, Rs, LFE at 24 bits; L and R at 16.
    let cases: [(u32, &[usize], u32); 2] = [(0x3f, &[1, 2, 0, 5, 3, 4], 24), (0x06, &[0, 1], 16)];
    for (speakers, order, bits) in cases {
        let source = tones(order.len(), 1024, bits);
        let frame = xll_frame(&source, speakers, bits, 12);
        let data = lossless_substream(&frame, AT_ONCE, order.len() as u32, bits);
        let out = Decoder::new().decode_frame(&data).unwrap();
        assert_eq!(out.profile, Profile::MasterAudio);
        assert_eq!((out.sample_rate, out.bits), (48000, bits));
        assert!(out.samples == interleave(&source, order), "{bits} bits");
    }
}

#[test]
fn two_bands_make_192_khz() {
    // L and R of the lower band, then of the upper one.
    let bands = |upper: i32| {
        let level = |v| vec![v; 1024];
        let source = [level(100_000), level(-70_000), level(upper), level(0)];
        lossless_substream(&xll_frame(&source, 0x06, 24, 14), AT_ONCE, 2, 24)
    };
    let mut decoder = Decoder::new();
    let first = decoder.decode_frame(&bands(0)).unwrap();
    let second = decoder.decode_frame(&bands(0)).unwrap();
    for out in [&first, &second] {
        assert_eq!((out.sample_rate, out.len()), (192_000, 2048));
        assert!(out.lossless);
    }
    // The level of the lower band is that of the whole: within rounding after
    // the filter has filled up, and across frames.
    let (Samples::I32(first), Samples::I32(second)) = (first.samples, second.samples) else {
        panic!("sample format");
    };
    for pair in first[2 * 14..].chunks(2).chain(second.chunks(2)) {
        assert!((pair[0] - 100_000).abs() < 40 && (pair[1] + 70_000).abs() < 40);
    }
    // A steady upper band is a tone at the highest frequency.
    let third = decoder.decode_frame(&bands(1000)).unwrap();
    let Samples::I32(third) = third.samples else {
        panic!("sample format");
    };
    let left: Vec<i32> = third
        .chunks(2)
        .skip(14)
        .map(|pair| pair[0] - 100_000)
        .collect();
    assert!(left
        .windows(2)
        .all(|v| (v[0] < 0) != (v[1] < 0) && v[0].abs() > 400));
}

#[test]
fn a_lossless_frame_may_arrive_before_it_is_due() {
    let frames = [24, 20].map(|bits| {
        let mut frame = xll_frame(&tones(2, 1024, bits), 0x06, 24, 12);
        frame.resize((frame.len() + 3) & !3, 0);
        frame
    });
    let all = frames.concat();
    let start = Start {
        buffer: 15,
        delay: 1,
    };
    let units = [
        lossless_substream(&all[..5000], Some(start), 2, 24),
        lossless_substream(&all[5000..9000], None, 2, 24),
        lossless_substream(&all[9000..], None, 2, 24),
    ];
    let mut decoder = Decoder::new();
    assert!(decoder.decode_frame(&units[0]).is_err(), "not due yet");
    for (unit, bits) in units[1..].iter().zip([24, 20]) {
        let out = decoder.decode_frame(unit).unwrap();
        assert!(out.samples == interleave(&tones(2, 1024, bits), &[0, 1]));
    }
}

#[test]
fn an_impossible_delay_is_an_error_and_not_a_wait() {
    let frame = xll_frame(&tones(2, 1024, 24), 0x06, 24, 12);
    let start = Start {
        buffer: 15,
        delay: u32::MAX,
    };
    let unit = lossless_substream(&frame, Some(start), 2, 24);
    let mut decoder = Decoder::new();
    for _ in 0..3 {
        let error = Error::Malformed("XLL decoding delay exceeds its buffer");
        assert_eq!(decoder.decode_frame(&unit), Err(error));
    }
}

/// Decodes damaged copies of `data`. The decoder must return, and its output
/// must stay in proportion.
fn mutate(data: &[u8], seed: u32, rounds: usize) {
    let mut random = Random(seed);
    let fixed_core = Options {
        core_only: true,
        fixed_point: true,
    };
    for _ in 0..rounds {
        let mut copy = data.to_vec();
        for _ in 0..random.range(1, 12) {
            let at = random.next() as usize % copy.len();
            match random.range(0, 9) {
                0..=4 => copy[at] ^= 1 << random.range(0, 7),
                5..=7 => copy[at] = random.next() as u8,
                8 => copy[at..].iter_mut().take(4).for_each(|b| *b = 0xff),
                _ => copy.truncate(at.max(20)),
            }
        }
        for options in [Options::default(), fixed_core] {
            let mut decoder = Decoder::with_options(options);
            for unit in Units::new(&copy) {
                if let Ok(frame) = decoder.decode_frame(unit) {
                    assert!(frame.channels <= 32 && frame.len() <= 2 * 8192);
                }
            }
        }
    }
}

#[test]
fn damaged_streams_do_no_harm() {
    mutate(&core_stream(11, 3), 5, 300);
    let frame = xll_frame(&tones(6, 1024, 24), 0x3f, 24, 12);
    let unit = lossless_substream(&frame, AT_ONCE, 6, 24);
    mutate(&[unit.clone(), unit].concat(), 6, 300);
}

/// The same on real streams, for a local run:
/// `OC_DTS_SAMPLES=<directory> cargo test --release -p oc-dts -- --ignored`.
#[test]
#[ignore = "needs sample files"]
fn damaged_samples_do_no_harm() {
    let directory = std::env::var("OC_DTS_SAMPLES").expect("OC_DTS_SAMPLES names a directory");
    let rounds = std::env::var("OC_DTS_ROUNDS").map_or(60, |v| v.parse().unwrap());
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        let extension = path.extension().and_then(|e| e.to_str());
        if matches!(extension, Some("dts" | "dtshd")) {
            let mut data = std::fs::read(&path).unwrap();
            data.truncate(60_000);
            (1..4).for_each(|seed| mutate(&data, seed * 77, rounds));
        }
    }
}
