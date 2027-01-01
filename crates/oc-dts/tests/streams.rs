//! Whole streams, written by the tests themselves.

mod writer;

use oc_dts::stream::Units;
use oc_dts::{Contents, Decoder, Downmix, Error, Frame, Options, Profile, Samples};
use writer::{
    aux_chunk, core_frame, core_frame_with, crc16, lossless_substream, rev2_chunk, substream,
    xll_frame, xll_frame_of, AssetSpec, CoreChannel, CoreExtras, Random, Set, Start, AT_ONCE,
};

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

fn decode(unit: &[u8], options: Options) -> Frame {
    Decoder::with_options(options).decode_frame(unit).unwrap()
}

fn integers(frame: &Frame) -> Vec<Vec<i32>> {
    let Samples::I32(samples) = &frame.samples else {
        panic!("sample format");
    };
    let channel = |ch| samples.iter().skip(ch).step_by(frame.channels).copied();
    (0..frame.channels)
        .map(|ch| channel(ch).collect())
        .collect()
}

fn floats(frame: &Frame) -> Vec<Vec<f32>> {
    let Samples::F32(samples) = &frame.samples else {
        panic!("sample format");
    };
    let channel = |ch| samples.iter().skip(ch).step_by(frame.channels).copied();
    (0..frame.channels)
        .map(|ch| channel(ch).collect())
        .collect()
}

fn unit_of(sets: &[Set], channels: u32) -> Vec<u8> {
    lossless_substream(&xll_frame_of(sets), AT_ONCE, channels, 24)
}

fn shifted(source: &[Vec<i32>], bits: u32) -> Vec<Vec<i32>> {
    let shift = |plane: &Vec<i32>| plane.iter().map(|v| v << bits).collect();
    source.iter().map(shift).collect()
}

const LEFT_RIGHT: u32 = 0x06;
const SURROUNDS: u32 = 0x18;

/// A number of bits and samples by channel.
type Source = (u32, Vec<Vec<i32>>);

/// Lossless frames in the less common forms, and what has to come out of each.
fn sets_of_all_kinds() -> (Vec<Vec<Set>>, Vec<Source>) {
    let (front, back) = (tones(2, 1024, 24), tones(2, 1024, 16));
    let (twenty, wide) = (tones(2, 1024, 20), tones(2, 1024, 31));
    let plain = Set::new(&front, LEFT_RIGHT, 24, 12);
    let narrow = Set::new(&back, SURROUNDS, 16, 12);
    let in_24 = Set {
        width: 24,
        ..Set::new(&twenty, LEFT_RIGHT, 20, 12)
    };
    let of_32 = Set::new(&wide, LEFT_RIGHT, 32, 12);
    let split = Set {
        low_bits: 8,
        ..of_32.clone()
    };
    let interpolated = Set {
        interpolation: 1,
        ..plain.clone()
    };
    let front_first = [front.clone(), shifted(&back, 8)].concat();
    let back_first = [shifted(&back, 8), front.clone()].concat();
    let sets = vec![
        vec![in_24],
        vec![plain.clone(), narrow.clone()],
        vec![
            Set::new(&back, LEFT_RIGHT, 16, 12),
            Set::new(&front, SURROUNDS, 24, 12),
        ],
        vec![of_32],
        vec![split],
        vec![interpolated],
    ];
    let want = vec![
        (24, shifted(&twenty, 4)),
        (24, front_first),
        (24, back_first),
        (32, wide.clone()),
        (32, wide),
        (24, front),
    ];
    (sets, want)
}

#[test]
fn sources_of_other_widths_come_back_whole() {
    let (sets, want) = sets_of_all_kinds();
    for (sets, (bits, want)) in sets.iter().zip(want) {
        let out = decode(&unit_of(sets, want.len() as u32), Options::default());
        assert_eq!(out.bits, bits);
        assert!(integers(&out) == want, "{} of {bits}", sets.len());
        // What the encoder interpolated is not the source.
        assert_eq!(out.lossless, sets[0].interpolation == 0);
    }
}

#[test]
fn channels_without_loudspeakers_keep_their_order() {
    let source = tones(3, 1024, 24);
    let mut set = Set::new(&source, 0, 24, 12);
    set.speakers = None;
    let out = decode(&unit_of(&[set.clone()], 3), Options::default());
    assert_eq!((out.channels, out.channel_mask), (3, 0));
    assert!(out.lossless && integers(&out) == source);
    let to_stereo = Options {
        downmix: Downmix::Stereo,
        ..Options::default()
    };
    let error = Decoder::with_options(to_stereo).decode_frame(&unit_of(&[set.clone()], 3));
    assert!(matches!(error, Err(Error::Unsupported(_))));

    // As a residual to a core nobody knows which channel it belongs to.
    set.on_core = 1;
    let unit = unit_of(&[set.clone()], 3);
    assert!(Decoder::new().decode_frame(&unit).is_err());

    // Two that are made for a surround decoder are left and right.
    set.on_core = 0;
    set.bands[0].truncate(2);
    set.mapping = Some(Vec::new());
    let mut asset = AssetSpec::new(xll_frame_of(&[set]), 2, 24);
    asset.representation = Some(2);
    let out = decode(&substream(0, &[asset], &[&[1]], &[]), Options::default());
    assert_eq!(out.channel_mask, 0x3);
    assert!(integers(&out) == source[..2]);
}

#[test]
fn a_sound_field_becomes_loudspeaker_feeds() {
    let source = tones(3, 1024, 20);
    let mut set = Set::new(&source, 0, 24, 12);
    // 8-bit gains in sixteenths, for C alone with channel 0 and 2, then for 5.1.
    let mut fields = vec![
        (1, 3),
        (1, 2),
        (0b101, 3),
        (0, 6),
        (1, 1),
        (0x01, 32),
        (16, 8),
        (16, 8),
    ];
    fields.extend([(0b111, 3), (5, 6), (1, 1), (0x3f, 32)]);
    for gains in [
        [16, 0, 0],
        [8, 8, 0],
        [8, -8, 0],
        [0, 0, 16],
        [0, 0, -16],
        [0, 0, 0],
    ] {
        fields.extend(gains.map(|gain: i32| (gain as u32 & 0xff, 8)));
    }
    set.mapping = Some(fields);
    let mut asset = AssetSpec::new(xll_frame_of(&[set]), 3, 24);
    asset.representation = Some(0);
    let out = decode(&substream(0, &[asset], &[&[1]], &[]), Options::default());
    assert_eq!(
        (out.channels, out.channel_mask, out.lossless),
        (6, 0x60f, false)
    );
    let out = integers(&out);
    for n in 0..1024 {
        let [w, x, y] = [0, 1, 2].map(|ch| source[ch][n]);
        assert!((2 * out[0][n] - (w + x)).abs() <= 1);
        assert!((2 * out[1][n] - (w - x)).abs() <= 1);
        assert_eq!([2, 3, 4, 5].map(|ch| out[ch][n]), [w, 0, y, -y]);
    }
}

#[test]
fn sets_of_half_the_sampling_frequency_are_doubled() {
    let front = tones(2, 1024, 24);
    let level = vec![vec![300_000; 512], vec![-50_000; 512]];
    let sets = [
        Set::new(&front, LEFT_RIGHT, 24, 13),
        Set::new(&level, SURROUNDS, 24, 12),
    ];
    let unit = unit_of(&sets, 4);
    let mut decoder = Decoder::new();
    let first = decoder.decode_frame(&unit).unwrap();
    let second = decoder.decode_frame(&unit).unwrap();
    for out in [&first, &second] {
        assert_eq!(
            (out.sample_rate, out.len(), out.lossless),
            (96000, 1024, false)
        );
        assert!(integers(out)[..2] == front);
    }
    let steady = |out: &Frame, from: usize| {
        let out = integers(out);
        out[2][from..].iter().all(|v| (v - 300_000).abs() < 120)
            && out[3][from..].iter().all(|v| (v + 50_000).abs() < 40)
    };
    assert!(steady(&first, 16) && steady(&second, 0));

    // 44.1 and 48 kHz do not go together.
    let odd = [sets[1].clone(), Set::new(&level, LEFT_RIGHT, 24, 6)];
    assert!(Decoder::new().decode_frame(&unit_of(&odd, 4)).is_err());
}

#[test]
fn two_of_four_bands_make_192_khz() {
    let level = |v| vec![vec![v; 1024]; 2];
    let mut set = Set::new(&level(100_000), LEFT_RIGHT, 24, 15);
    set.bands.extend([level(0), level(7000), level(9000)]);
    let out = decode(&unit_of(&[set], 2), Options::default());
    assert_eq!((out.sample_rate, out.source_rate), (192_000, 384_000));
    assert!(!out.lossless && out.len() == 2048);
    assert!(integers(&out)[0][14..]
        .iter()
        .all(|v| (v - 100_000).abs() < 40));
}

#[test]
fn every_arrangement_of_the_standard_decodes() {
    let mut random = Random(77);
    let lfe = [40; 8];
    for (arrangement, count, mask) in [
        (10, 6, 0x6cb),
        (11, 6, 0x83f),
        (12, 6, 0x13f),
        (13, 7, 0x6cf),
        (14, 8, 0x6fb),
        (15, 8, 0x7cf),
    ] {
        let channels: Vec<_> = (0..count)
            .map(|_| CoreChannel::noise(&mut random, 90))
            .collect();
        let frame = core_frame(arrangement, &channels, &lfe);
        let out = decode(&frame, Options::default());
        assert_eq!((out.channels, out.channel_mask), (count + 1, mask));
        // Each channel is the one that a frame with nothing else has.
        let out = floats(&out);
        for channel in &channels {
            let alone = decode(
                &core_frame(0, std::slice::from_ref(channel), &lfe),
                Options::default(),
            );
            let alone = floats(&alone);
            assert!(out.contains(&alone[0]) && out.contains(&alone[1]));
        }
    }
    let channels = [CoreChannel::noise(&mut random, 90)];
    let user_defined = core_frame(16, &channels, &lfe);
    assert!(Decoder::new().decode_frame(&user_defined).is_err());
}

#[test]
fn the_end_of_a_sequence_has_its_length() {
    let mut random = Random(5);
    let channels = [CoreChannel::noise(&mut random, 90)];
    let whole = decode(&core_frame(0, &channels, &[50; 8]), Options::default());
    for (end, length) in [((1, 0), 513), ((31, 0), 543), ((20, 5), 692)] {
        let extras = CoreExtras {
            end: Some(end),
            ..CoreExtras::default()
        };
        let frame = core_frame_with(0, &channels, &[50; 8], &extras);
        let out = decode(&frame, Options::default());
        assert_eq!(out.len(), length);
        assert_eq!(out.dropped.is_some(), end.1 > 0);
        let (whole, out) = (floats(&whole), floats(&out));
        assert!(
            whole[0] == out[0][..512]
                && out[0][length - end.0 as usize..].iter().all(|&v| v == 0.0)
        );
    }
}

fn ratio(part: &[f32], whole: &[f32]) -> f64 {
    let sum = |f: fn(f64, f64) -> f64| -> f64 {
        let pairs = part.iter().zip(whole);
        pairs.map(|(&a, &b)| f(a.into(), b.into())).sum()
    };
    sum(|a, b| a * b) / sum(|_, b| b * b)
}

fn gain(decibels: f64) -> f64 {
    10f64.powf(decibels / 20.0)
}

const COMPRESSED: Options = Options {
    core_only: false,
    fixed_point: false,
    compress: true,
    normalize_dialogue: true,
    downmix: Downmix::Off,
    asset: 0,
    presentation: None,
};

#[test]
fn core_metadata_changes_the_level_only_when_asked() {
    let mut random = Random(9);
    let channels = [CoreChannel::noise(&mut random, 90)];
    let with = |range, level, chunks| {
        let extras = CoreExtras {
            range,
            level: Some(level),
            chunks,
            ..CoreExtras::default()
        };
        core_frame_with(0, &channels, &[50; 8], &extras)
    };
    let plain = decode(&with(None, (7, 0), Vec::new()), Options::default());
    let plain = floats(&plain);
    // Code 127 is 0 dB. The second chunk has one for each half of the frame.
    let cases = [
        (with(Some(103), (7, 4), Vec::new()), [-10.0, -10.0]),
        (with(Some(103), (6, 2), Vec::new()), [-24.0, -24.0]),
        (with(None, (5, 9), Vec::new()), [0.0, 0.0]),
        (
            with(Some(103), (7, 4), rev2_chunk(1, &[135, 119], 3)),
            [-1.0, -5.0],
        ),
        (
            with(Some(103), (7, 4), rev2_chunk(2, &[135, 119], 3)),
            [-3.0, -3.0],
        ),
    ];
    for (frame, want) in &cases {
        assert!(floats(&decode(frame, Options::default())) == plain);
        let out = floats(&decode(frame, COMPRESSED));
        for (out, plain) in out.iter().zip(&plain) {
            for (half, want) in want.iter().enumerate() {
                let range = half * 256..half * 256 + 256;
                let found = ratio(&out[range.clone()], &plain[range]);
                assert!((found / gain(*want) - 1.0).abs() < 1e-5, "{found} {want}");
            }
        }
    }
    // A damaged chunk does not count.
    let mut frame = cases[3].0.clone();
    let end = frame.len() - 6;
    frame[end] ^= 1;
    let out = floats(&decode(&frame, COMPRESSED));
    assert!((ratio(&out[0], &plain[0]) / gain(-10.0) - 1.0).abs() < 1e-5);
}

#[test]
fn stereo_uses_the_coefficients_of_the_stream() {
    let mut random = Random(13);
    let channels: Vec<_> = (0..5)
        .map(|_| CoreChannel::noise(&mut random, 90))
        .collect();
    // C, L, R, Ls, Rs, LFE in steps of 1/8 dB below 241 for 0 dB; without the
    // highest bit the sign is negative.
    let codes = [
        193 + 256,
        241 + 256,
        0,
        217,
        0,
        145 + 256,
        193 + 256,
        0,
        241 + 256,
        0,
        217,
        0,
    ];
    let extras = CoreExtras {
        chunks: aux_chunk(2, &codes),
        ..CoreExtras::default()
    };
    let frame = core_frame_with(9, &channels, &[50; 8], &extras);
    let all = decode(&frame, Options::default());
    let [l, r, c, lfe, ls, rs]: [Vec<f32>; 6] = floats(&all).try_into().unwrap();
    let mixed = |downmix| {
        let options = Options {
            downmix,
            ..Options::default()
        };
        let out = decode(&frame, options);
        assert_eq!((out.channels, out.channel_mask), (2, 0x3));
        floats(&out)
    };
    let peak = floats(&all)
        .concat()
        .iter()
        .fold(0f32, |peak, v| peak.max(v.abs()));
    let close = |found: &[f32], parts: &[(&[f32], f64)]| {
        found.iter().enumerate().all(|(n, &v)| {
            let want: f64 = parts.iter().map(|(p, gain)| f64::from(p[n]) * gain).sum();
            (f64::from(v) - want).abs() < 6e-5 * f64::from(peak)
        })
    };
    let g = 0.5f64.sqrt();
    for out in [mixed(Downmix::Auto), mixed(Downmix::Matrix)] {
        assert!(close(
            &out[0],
            &[(&l, 1.0), (&c, gain(-6.0)), (&ls, -g), (&lfe, gain(-12.0))]
        ));
        assert!(close(&out[1], &[(&r, 1.0), (&c, gain(-6.0)), (&rs, -g)]));
    }
    // There are none for conventional stereo.
    let out = mixed(Downmix::Stereo);
    let (half, one) = (
        0.5f64.sqrt() / (1.0 + 2f64.sqrt()),
        1.0 / (1.0 + 2f64.sqrt()),
    );
    assert!(close(&out[0], &[(&l, one), (&c, half), (&ls, half)]));
}

#[test]
fn stereo_inside_a_lossless_stream_is_used_as_it_is() {
    // The front channels contain C 3 dB lower, and are 6 dB lower for that.
    let source = tones(3, 1024, 22);
    let (codes, scale) = ([193 + 256, 217 + 256].repeat(2), gain(-6.0));
    // D.11 has the root of 1/2 for -3 dB.
    let (inverse, g) = (1.0 / scale, 0.5f64.sqrt());
    let front: Vec<Vec<i32>> = source[1..]
        .iter()
        .map(|plane| {
            let pairs = plane.iter().zip(&source[0]);
            pairs
                .map(|(&v, &c)| v + (f64::from(c) * g * inverse).round() as i32)
                .collect()
        })
        .collect();
    let center = Set {
        mix: Some(codes),
        ..Set::new(&source[..1], 0x01, 24, 12)
    };
    let sets = [Set::new(&front, LEFT_RIGHT, 24, 12), center];
    let mut asset = AssetSpec::new(xll_frame_of(&sets), 3, 24);
    (asset.range, asset.stereo_range) = (Some(103), Some(119));
    let unit = substream(0, &[asset], &[&[1]], &[]);

    let all = integers(&decode(&unit, Options::default()));
    for (found, want) in all.iter().zip([1, 2, 0]) {
        let pairs = found.iter().zip(&source[want]);
        assert!(pairs.map(|(a, b)| (a - b).abs()).max() <= Some(200));
    }
    for (compress, more) in [(false, 0.0), (true, -2.0)] {
        let options = Options {
            downmix: Downmix::Auto,
            compress,
            ..Options::default()
        };
        let out = decode(&unit, options);
        assert!(!out.lossless && out.channels == 2);
        for (found, source) in integers(&out).iter().zip(&source[1..]) {
            for (n, &v) in found.iter().enumerate() {
                let want = f64::from(source[n]) * scale + f64::from(all[2][n]) * g;
                assert!((f64::from(v) - want * gain(more)).abs() < 200.0);
            }
        }
    }
}

/// A film in stereo and a comment in mono, which the second presentation has 6
/// dB lower in both channels. `limit` is for the range control before the mix.
fn two_assets(limit: u32) -> Vec<u8> {
    let film = xll_frame(&tones(2, 1024, 23), LEFT_RIGHT, 24, 12);
    let comment = xll_frame(&tones(1, 1024, 22), 0x01, 24, 12);
    let mut film = AssetSpec::new(film, 2, 24);
    film.range = Some(103);
    let mut comment = AssetSpec::new(comment, 1, 24);
    comment.index = 1;
    comment.kind = Some((3, *b"eng"));
    comment.level = Some(5);
    // 3 dB louder in all, range control of both, the film 12 dB lower.
    comment.mix = Some(vec![
        (0, 1),
        (36, 6),
        (2, 2),
        (limit, 3),
        (0, 1),
        (37, 6),
        (0b11, 2),
        (49, 6),
        (49, 6),
    ]);
    substream(0, &[film, comment], &[&[0b01], &[0b11]], &[0x02])
}

#[test]
fn an_asset_of_several_can_be_chosen() {
    let unit = two_assets(7);
    let contents = Contents::of(&unit);
    assert_eq!(contents.presentations, [vec![0], vec![0, 1]]);
    let details = contents.assets[1]
        .as_ref()
        .unwrap()
        .details
        .as_ref()
        .unwrap();
    assert_eq!((details.kind, details.language), (Some(3), Some(*b"eng")));
    for (asset, want) in [(0, tones(2, 1024, 23)), (1, tones(1, 1024, 22))] {
        let options = Options {
            asset,
            ..Options::default()
        };
        let out = decode(&unit, options);
        assert!(out.lossless && integers(&out) == want);
    }
    for options in [
        Options {
            asset: 2,
            ..Options::default()
        },
        Options {
            presentation: Some(2),
            ..Options::default()
        },
    ] {
        assert!(Decoder::with_options(options).decode_frame(&unit).is_err());
    }
    // A core without a descriptor is the first when the other asset says that it
    // is not that.
    let mut random = Random(3);
    let core = core_frame(0, &[CoreChannel::noise(&mut random, 90)], &[0; 8]);
    let mut comment = AssetSpec::new(xll_frame(&tones(1, 1024, 22), 0x01, 24, 12), 1, 24);
    comment.index = 1;
    let both = [core, substream(0, &[comment], &[&[0b11]], &[])].concat();
    assert_eq!(Contents::of(&both).assets.len(), 2);
    assert_eq!(decode(&both, Options::default()).profile, Profile::Core);
    let second = Options {
        asset: 1,
        ..Options::default()
    };
    assert!(integers(&decode(&both, second)) == tones(1, 1024, 22));
}

#[test]
fn a_presentation_mixes_its_assets() {
    let (film, comment) = (tones(2, 1024, 23), tones(1, 1024, 22));
    let check = |limit, options: Options, film_gain: f64, comment_gain: f64| {
        let out = decode(&two_assets(limit), options);
        assert!(!out.lossless && out.channels == 2);
        for (out, film) in integers(&out).iter().zip(&film) {
            for (n, &v) in out.iter().enumerate() {
                let want = f64::from(film[n]) * gain(film_gain + 3.0)
                    + f64::from(comment[0][n]) * gain(comment_gain + 3.0);
                assert!((f64::from(v) - want).abs() < 300.0, "{v} {want}");
            }
        }
    };
    let options = Options {
        presentation: Some(1),
        ..Options::default()
    };
    check(7, options, -12.0, -6.0);
    let compress = Options {
        compress: true,
        ..options
    };
    // The film has -6 dB, and with a limit of 60 % as much less of it.
    check(7, compress, -18.0, -6.0);
    check(4, compress, -15.6, -6.0);
    let normalize = Options {
        normalize_dialogue: true,
        ..options
    };
    check(7, normalize, -12.0, -11.0);
    // One asset alone stays as it is.
    let first = Options {
        presentation: Some(0),
        ..Options::default()
    };
    let out = decode(&two_assets(7), first);
    assert!(out.lossless && integers(&out) == film);
}

/// Decodes damaged copies of `data`. The decoder must return, and its output
/// must stay in proportion.
fn mutate(data: &[u8], seed: u32, rounds: usize) {
    let mut random = Random(seed);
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
        decode_in_all_ways(&copy);
    }
}

fn decode_in_all_ways(data: &[u8]) {
    let fixed_core = Options {
        core_only: true,
        fixed_point: true,
        ..Options::default()
    };
    let mixed = Options {
        compress: true,
        normalize_dialogue: true,
        downmix: Downmix::Auto,
        ..Options::default()
    };
    let together = Options {
        presentation: Some(1),
        ..mixed
    };
    let second = Options {
        asset: 1,
        downmix: Downmix::Matrix,
        ..Options::default()
    };
    for options in [Options::default(), fixed_core, mixed, together, second] {
        let mut decoder = Decoder::with_options(options);
        for unit in Units::new(data) {
            if let Ok(frame) = decoder.decode_frame(unit) {
                assert!(frame.channels <= 256 && frame.len() <= 2 * 8192);
            }
        }
    }
}

/// Changes a few bits of a header of a lossless frame, or of its substream, and
/// makes the checksum right again, so that the decoder has to believe it.
fn mutate_headers(unit: &[u8], random: &mut Random) -> Vec<u8> {
    let mut copy = unit.to_vec();
    let sync = [0x41, 0xa2, 0x95, 0x47];
    let at = copy.windows(4).position(|w| w == sync).unwrap();
    let size = |data: &[u8]| (usize::from(data[0]) << 2 | usize::from(data[1]) >> 6) + 1;
    // The checksums are at the end of each, and do not cover their start.
    let mut parts = vec![(5, at), (at + 4, at + 15)];
    let sets = copy[at + 9] >> 3 & 0xf;
    let mut start = at + 15;
    for _ in 0..sets + 1 {
        let Some(head) = copy.get(start..start + 2) else {
            break;
        };
        let end = start + size(head);
        if end > copy.len() {
            break;
        }
        parts.push((start, end));
        start = end;
    }
    let (from, to) = parts[random.next() as usize % parts.len()];
    for _ in 0..random.range(1, 4) {
        let bit = random.next() as usize % ((to - from - 2) * 8);
        copy[from + bit / 8] ^= 0x80 >> (bit % 8);
    }
    let crc = crc16(&copy[from..to - 2]);
    copy[to - 2..to].copy_from_slice(&crc.to_be_bytes());
    copy
}

#[test]
fn headers_that_lie_do_no_harm() {
    let rounds = std::env::var("OC_DTS_ROUNDS").map_or(60, |v| v.parse().unwrap());
    let (sets, _) = sets_of_all_kinds();
    let mut units: Vec<Vec<u8>> = sets.iter().map(|sets| unit_of(sets, 6)).collect();
    units.push(two_assets(7));
    let quarter = vec![vec![1000; 512]; 2];
    let mut upper = Set::new(&tones(2, 512, 24), LEFT_RIGHT, 24, 15);
    upper
        .bands
        .extend([quarter.clone(), quarter.clone(), quarter.clone()]);
    units.push(unit_of(&[upper, Set::new(&quarter, SURROUNDS, 24, 13)], 4));
    let center = Set {
        mix: Some([193 + 256, 217 + 256].repeat(2)),
        ..Set::new(&quarter[..1], 0x01, 24, 12)
    };
    units.push(unit_of(
        &[Set::new(&quarter, LEFT_RIGHT, 24, 12), center],
        3,
    ));
    let mut random = Random(31);
    for unit in &units {
        for _ in 0..rounds {
            let damaged = mutate_headers(unit, &mut random);
            decode_in_all_ways(&[&unit[..], &damaged, unit].concat());
        }
    }
}

#[test]
fn damaged_streams_do_no_harm() {
    mutate(&core_stream(11, 3), 5, 300);
    let frame = xll_frame(&tones(6, 1024, 24), 0x3f, 24, 12);
    let unit = lossless_substream(&frame, AT_ONCE, 6, 24);
    mutate(&[unit.clone(), unit].concat(), 6, 300);
    mutate(&two_assets(0).repeat(2), 7, 300);
    let (sets, _) = sets_of_all_kinds();
    for (seed, set) in sets.iter().enumerate() {
        mutate(&unit_of(set, 6).repeat(2), 8 + seed as u32, 60);
    }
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
