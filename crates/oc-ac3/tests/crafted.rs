//! Streams that were written for these tests, with tools that encoders hardly use.
//!
//! What they decode to was compared with other decoders when they were made, as
//! docs/details.md says. Here each channel has to keep its level, and its product with
//! a fixed signal, which changes with the place and the sign of every sample.

use oc_ac3::stream::{find_unit, Found};
use oc_ac3::{
    Compression, Decoder, Description, Downmix, Error, Kind, Options, Speaker, MAX_SAMPLES,
};

macro_rules! stream {
    ($name:literal) => {
        ($name, &include_bytes!(concat!("data/", $name))[..])
    };
}

const EXACT: Options = Options {
    compression: Compression::Off,
    normalize_dialogue: false,
    downmix: Downmix::Off,
    verify: true,
    dither: false,
    programme: 0,
    associated: None,
};

fn units(mut data: &[u8]) -> Vec<&[u8]> {
    let mut units = Vec::new();
    while let Found::Unit(unit) = find_unit(data, true) {
        units.push(&data[unit.start..unit.end]);
        data = &data[unit.end..];
    }
    units
}

fn decode(data: &[u8], options: Options) -> (Vec<Speaker>, Vec<f32>) {
    let mut decoder = Decoder::new(options);
    let (mut speakers, mut samples) = (Vec::new(), Vec::new());
    for unit in units(data) {
        let sound = decoder.decode(unit, &mut samples).unwrap();
        speakers = sound.speakers;
    }
    (speakers, samples)
}

/// A channel, its level, and its product with the signal, in millionths.
type Measure = (Speaker, i64, i64);

fn measure(samples: &[f32], speakers: &[Speaker]) -> Vec<Measure> {
    let length = (samples.len() / speakers.len()) as f64;
    let of_channel = |(channel, &speaker)| {
        let (mut square, mut product) = (0.0, 0.0);
        for (n, frame) in samples.chunks_exact(speakers.len()).enumerate() {
            let sample = f64::from(frame[channel]);
            square += sample * sample;
            product += sample * ((n * n % 9973) as f64 * 0.63).sin();
        }
        let in_millionths = |x: f64| (x * 1e6).round() as i64;
        let level = in_millionths((square / length).sqrt());
        (speaker, level, in_millionths(product / length.sqrt()))
    };
    speakers.iter().enumerate().map(of_channel).collect()
}

fn level(samples: &[f32]) -> f64 {
    let square: f64 = samples.iter().map(|&s| f64::from(s).powi(2)).sum();
    (square / samples.len() as f64).sqrt()
}

#[test]
fn every_tool_decodes_as_it_did_when_it_was_compared() {
    use Speaker::*;
    type Case<'a> = ((&'a str, &'a [u8]), &'a [Measure]);
    let cases: [Case; 19] = [
        (
            stream!("dual_mono.ac3"),
            &[(Left, 119_895, 116_627), (Right, 131_988, -88_377)],
        ),
        (
            stream!("coupling.ac3"),
            &[
                (Left, 118_278, 162_373),
                (Right, 105_869, 6638),
                (Center, 95_795, 50_313),
                (Lfe, 55_137, -75_065),
                (LeftSurround, 82_030, -18_723),
                (RightSurround, 94_587, 27_542),
            ],
        ),
        (
            stream!("phases.ac3"),
            &[(Left, 147_151, 16_796), (Right, 138_303, -85_950)],
        ),
        (
            stream!("version_9.ac3"),
            &[(Left, 154_613, -4889), (Right, 159_828, -295_482)],
        ),
        (stream!("version_10.ac3"), &[(Center, 115_269, -26_408)]),
        (
            stream!("coupling.ec3"),
            &[
                (Left, 101_673, 38_791),
                (Right, 58_913, 10_230),
                (Center, 59_917, -858),
                (Lfe, 15_379, -12_140),
                (LeftSurround, 71_980, 52_353),
                (RightSurround, 77_339, -3589),
            ],
        ),
        (
            stream!("blocks_1.ec3"),
            &[
                (Left, 75_618, -68_280),
                (Right, 122_011, -216_762),
                (Center, 98_389, 9404),
                (Lfe, 25_010, -22_935),
                (LeftSurround, 106_503, -74_887),
                (RightSurround, 108_308, 55_394),
            ],
        ),
        (
            stream!("blocks_2.ec3"),
            &[(Left, 114_447, 27_806), (Right, 120_617, 60_033)],
        ),
        (
            stream!("blocks_3.ec3"),
            &[(Left, 165_656, 136_852), (Right, 137_608, 47_247)],
        ),
        (
            stream!("hybrid.ec3"),
            &[
                (Left, 194_060, 78_297),
                (Right, 198_856, -85_622),
                (Center, 185_055, 21_603),
                (Lfe, 31_722, -7313),
                (LeftSurround, 181_960, -112_558),
                (RightSurround, 192_672, 18_973),
            ],
        ),
        (
            stream!("hybrid_high.ec3"),
            &[(Center, 470_614, -73_538), (Lfe, 142_092, -119_404)],
        ),
        (
            stream!("extension.ec3"),
            &[
                (Left, 96_669, -46_117),
                (Right, 99_531, -95_363),
                (Center, 131_714, 119_909),
                (Lfe, 39_938, 15_746),
                (LeftSurround, 157_310, -41_119),
                (RightSurround, 110_565, 10_695),
            ],
        ),
        (
            stream!("enhanced_coupling.ec3"),
            &[
                (Left, 101_794, -103_680),
                (Right, 112_024, -147_767),
                (Center, 129_769, -109_750),
                (Lfe, 39_464, 30_149),
                (LeftSurround, 123_407, -111_341),
                (RightSurround, 141_913, -34_692),
            ],
        ),
        (
            stream!("enhanced_coupling_low.ec3"),
            &[(Left, 31_168, 4724), (Right, 44_701, -16_772)],
        ),
        (stream!("transients.ec3"), &[(Center, 114_583, 66_255)]),
        (
            stream!("rear_7_1.ec3"),
            &[
                (Left, 121_535, 67_896),
                (Right, 167_102, -207_510),
                (Center, 136_282, -36_900),
                (Lfe, 33_545, -26_657),
                (LeftRear, 101_497, -49_263),
                (RightRear, 132_564, 278_772),
                (LeftSurround, 121_168, -131_542),
                (RightSurround, 68_177, 21_460),
            ],
        ),
        (
            stream!("height_5_1_4.ec3"),
            &[
                (Left, 121_535, 67_896),
                (Right, 167_102, -207_510),
                (Center, 136_282, -36_900),
                (Lfe, 33_545, -26_657),
                (LeftSurround, 105_647, 30_985),
                (RightSurround, 86_686, 49_837),
                (LeftTopFront, 121_168, -131_542),
                (RightTopFront, 68_177, 21_460),
                (LeftTopSurround, 101_497, -49_263),
                (RightTopSurround, 132_564, 278_772),
            ],
        ),
        (
            stream!("half_rate.ec3"),
            &[(Left, 148_842, -61_607), (Right, 183_133, -34_962)],
        ),
        (
            stream!("half_rate_shifted.ec3"),
            &[(Left, 154_622, -154_885), (Right, 141_074, 230_230)],
        ),
    ];
    for ((name, data), want) in cases {
        let (speakers, samples) = decode(data, EXACT);
        let found = measure(&samples, &speakers);
        let is_close = |(a, b): (&Measure, &Measure)| {
            a.0 == b.0 && (a.1 - b.1).abs() <= 3 && (a.2 - b.2).abs() <= 30
        };
        let same = found.len() == want.len() && found.iter().zip(want).all(is_close);
        assert!(same, "{name}: {found:?}");
    }
}

#[test]
fn a_damaged_frame_is_an_error_and_what_follows_starts_from_silence() {
    let (_, data) = stream!("coupling.ac3");
    let units = units(data);
    let mut decoder = Decoder::new(EXACT);
    let mut samples = Vec::new();
    decoder.decode(units[0], &mut samples).unwrap();
    let before = samples.clone();
    for at in [6, 100, units[1].len() - 1] {
        let mut damaged = units[1].to_vec();
        damaged[at] ^= 4;
        let result = decoder.decode(&damaged, &mut samples);
        assert!(
            matches!(result, Err(Error::Malformed(_))),
            "{at}: {result:?}"
        );
        assert!(samples == before);
    }
    let result = decoder.decode(&units[1][..300], &mut samples);
    assert!(matches!(result, Err(Error::Malformed(_))) && samples == before);
    samples.clear();
    decoder.decode(units[2], &mut samples).unwrap();
    let mut fresh = Vec::new();
    Decoder::new(EXACT).decode(units[2], &mut fresh).unwrap();
    assert!(samples == fresh);
}

#[test]
fn check_sums_can_be_ignored() {
    let (_, data) = stream!("version_10.ac3");
    let mut unit = units(data)[0].to_vec();
    let last = unit.len() - 1;
    unit[last] ^= 1;
    let mut samples = Vec::new();
    assert!(Decoder::new(EXACT).decode(&unit, &mut samples).is_err());
    let lenient = Options {
        verify: false,
        ..EXACT
    };
    Decoder::new(lenient).decode(&unit, &mut samples).unwrap();
    assert_eq!(samples.len(), 1536);
}

#[test]
fn a_packet_can_have_several_units_in_either_order() {
    for (name, data) in [stream!("rear_7_1.ec3"), stream!("blocks_1.ec3")] {
        let (speakers, want) = decode(data, EXACT);
        let swapped: Vec<u8> = data.chunks(2).flat_map(|w| [w[1], w[0]]).collect();
        for packet in [data, &swapped] {
            let mut samples = Vec::new();
            let sound = Decoder::new(EXACT).decode(packet, &mut samples).unwrap();
            assert!(samples == want, "{name}");
            let description = Description::of(packet).unwrap();
            assert_eq!(
                (&sound.speakers, sound.samples),
                (&speakers, description.samples)
            );
            assert_eq!(description.speakers, speakers);
        }
    }
}

#[test]
fn one_of_several_programmes_is_decoded() {
    // Other frames as substream 1, which is the three bits after those of the kind.
    let (_, data) = stream!("blocks_2.ec3");
    let (_, second) = stream!("enhanced_coupling_low.ec3");
    let mut both = Vec::new();
    for (unit, other) in units(data).into_iter().zip(units(second).chunks(2)) {
        both.extend_from_slice(unit);
        let mut other = other.concat();
        let middle = units(&other)[1].len();
        let middle = other.len() - middle;
        other[2] |= 1 << 3;
        other[middle + 2] |= 1 << 3;
        both.extend_from_slice(&other);
    }
    let description = Description::of(units(&both)[0]).unwrap();
    assert_eq!((description.others, description.dependent), (2, 0));
    assert_eq!(description.header.kind, Kind::Independent);
    let count = units(&both).len();
    let (speakers, want) = decode(data, EXACT);
    let (_, found) = decode(&both, EXACT);
    assert!(speakers.len() == 2 && found[..] == want[..count * 2 * 512]);
    // Changed headers have wrong check sums.
    let options = Options {
        programme: 1,
        verify: false,
        ..EXACT
    };
    let (_, want) = decode(second, EXACT);
    let (_, found) = decode(&both, options);
    assert!(!found.is_empty() && found[..] == want[..found.len()]);
    let options = Options {
        programme: 2,
        ..options
    };
    let result = Decoder::new(options).decode(&both, &mut Vec::new());
    assert!(matches!(result, Err(Error::Malformed(_))));
}

#[test]
fn fewer_channels_come_out_if_wanted() {
    let (_, data) = stream!("rear_7_1.ec3");
    for downmix in [Downmix::Auto, Downmix::Stereo, Downmix::Matrix] {
        let options = Options { downmix, ..EXACT };
        let (speakers, samples) = decode(data, options);
        assert_eq!(speakers, [Speaker::Left, Speaker::Right]);
        assert!(level(&samples) > 0.05);
    }
    // Made for the speakers of the track if a unit has others.
    let (_, stereo) = stream!("version_9.ac3");
    let mut decoder = Decoder::new(EXACT);
    decoder.set_speakers(&[Speaker::Left, Speaker::Right, Speaker::Center, Speaker::Lfe]);
    let mut samples = Vec::new();
    let sound = decoder.decode(units(stereo)[0], &mut samples).unwrap();
    assert_eq!((sound.speakers.len(), samples.len()), (4, 4 * 1536));
    assert!(samples.chunks(4).all(|frame| frame[2..] == [0.0, 0.0]));
}

#[test]
fn speech_gets_the_same_level_if_wanted() {
    let (_, data) = stream!("version_9.ac3");
    let dialogue = Description::of(units(data)[0])
        .unwrap()
        .header
        .dialogue_level[0];
    let normalize_dialogue = true;
    let options = Options {
        normalize_dialogue,
        ..EXACT
    };
    let (exact, normal) = (decode(data, EXACT).1, decode(data, options).1);
    let change = 20.0 * (level(&normal) / level(&exact)).log10();
    assert!(
        (change - (f64::from(dialogue) - 31.0)).abs() < 1e-3,
        "{change}"
    );
}

#[test]
fn a_stream_that_ends_anywhere_is_no_panic() {
    for (_, data) in [
        stream!("hybrid.ec3"),
        stream!("phases.ac3"),
        stream!("extension.ec3"),
    ] {
        let unit = units(data)[0];
        let lenient = Options {
            verify: false,
            ..EXACT
        };
        let mut decoder = Decoder::new(lenient);
        for length in (0..unit.len()).step_by(9) {
            // As if the rest of the frame were zeros, and without it.
            let mut short = unit[..length].to_vec();
            let mut samples = Vec::new();
            assert!(decoder.decode(&short, &mut samples).is_err());
            short.resize(unit.len(), 0);
            let _ = decoder.decode(&short, &mut samples);
        }
    }
}

#[test]
fn a_packet_has_a_second_of_sound_at_most() {
    let (_, short) = stream!("blocks_1.ec3");
    let (_, long) = stream!("rear_7_1.ec3");
    let (first, rest) = (units(short)[0], units(long));
    let several = |count: usize| {
        let rest = rest.iter().copied().cycle().take(count);
        rest.collect::<Vec<_>>().concat()
    };
    let mut samples = vec![0.5; 7];
    let mut decoder = Decoder::new(EXACT);
    decoder.set_speakers(&[Speaker::Left, Speaker::Right]);
    let sound = decoder.decode(&several(32), &mut samples).unwrap();
    assert_eq!(sound.samples, MAX_SAMPLES);
    // The first unit is no measure for the others.
    let uneven = [first, &several(500)].concat();
    assert_eq!(Description::of(&uneven).unwrap().samples, 256 + 500 * 1536);
    // What cannot be described has as little.
    let refused = [&several(500), &b"no frame"[..]].concat();
    assert!(Description::of(&refused).is_err());
    for packet in [uneven, refused] {
        let mut samples = vec![0.5; 7];
        let result = decoder.decode(&packet, &mut samples);
        assert!(matches!(result, Err(Error::Unsupported(what)) if what.contains("a second")));
        assert!(samples == [0.5; 7]);
        assert!(
            samples.capacity() <= 2 * (7 + 2 * MAX_SAMPLES),
            "{}",
            samples.capacity()
        );
    }
}

fn crc(data: &[u8]) -> u16 {
    let bit = |crc: u16| (crc << 1) ^ ((crc >> 15) * 0x8005);
    let byte = |crc: u16, &byte: &u8| (0..8).fold(crc ^ u16::from(byte) << 8, |crc, _| bit(crc));
    data.iter().fold(0, byte)
}

/// The same frame as another substream, with these values of so many bits as its mixing
/// metadata: of a frame that has neither those nor `compr`, and is not 1+1.
fn with_mixing(frame: &[u8], substream: u8, fields: &[(u32, u32)]) -> Vec<u8> {
    let to_bits = |value: u32, count: u32| (0..count).rev().map(move |bit| value >> bit & 1);
    let bits = frame.iter().flat_map(|&byte| to_bits(byte.into(), 8));
    let bits: Vec<u32> = bits.collect();
    // syncword, strmtyp, substreamid, frmsiz, fscod, numblkscod, acmod, lfeon, bsid,
    // dialnorm, compre
    let at = 16 + 2 + 3 + 11 + 2 + 2 + 3 + 1 + 5 + 5 + 1;
    assert_eq!(bits[at - 1..=at], [0, 0]);
    let end = bits.len() - 18;
    let mut new = [&bits[..at], &[1]].concat();
    new.extend(
        fields
            .iter()
            .flat_map(|&(value, count)| to_bits(value, count)),
    );
    new.extend(&bits[at + 1..end]);
    new.resize((new.len() + 18).next_multiple_of(16) - 18, 0);
    new.extend([0; 18]);
    let pack = |byte: &[u32]| byte.iter().fold(0, |byte, &bit| byte << 1 | bit as u8);
    let mut new: Vec<u8> = new.chunks(8).map(pack).collect();
    let size = new.len() as u16 / 2 - 1;
    new[2] = substream << 3 | (size >> 8) as u8;
    new[3] = size as u8;
    let end = new.len() - 2;
    let sum = crc(&new[2..end]).to_be_bytes();
    new[end..].copy_from_slice(&sum);
    new
}

#[test]
fn an_associated_programme_is_mixed_as_it_says() {
    let (_, main) = stream!("hybrid.ec3");
    let (_, other) = stream!("transients.ec3");
    // -6 dB for itself, -10 dB for the other one and -12 more for its left surround
    // channel, in 4 bytes, and halfway between center and right.
    let fields = [
        &[(1, 1), (45, 6), (1, 1), (41, 6), (3, 2), (2, 5)][..],
        &[(1, 1), (0, 5), (0, 3), (1, 1), (8, 4), (0, 18)],
        &[(1, 1), (10, 8), (0, 6), (0, 1)],
    ]
    .concat();
    let pairs = units(main).into_iter().zip(units(other));
    let both = pairs.flat_map(|(main, other)| {
        let other = with_mixing(other, 1, &fields);
        [main, &other].concat()
    });
    let both: Vec<u8> = both.collect();
    let gain = |db: f32| 10f32.powf(db / 20.0);
    let mix = |options: Options, main_gain: &[f32], other_gain: &[f32]| {
        let count = main_gain.len();
        let (speakers, main) = decode(main, options);
        let (_, other) = decode(other, EXACT);
        assert_eq!(speakers.len(), count);
        let options = Options {
            associated: Some(1),
            ..options
        };
        let (_, found) = decode(&both, options);
        assert_eq!(found.len(), main.len());
        for (n, sample) in found.iter().enumerate() {
            let (frame, channel) = (n / count, n % count);
            let want = main[n] * main_gain[channel] + other[frame] * other_gain[channel];
            assert!((sample - want).abs() < 2e-6, "{n}: {sample} {want}");
        }
        // The same in one packet, and without the other programme.
        let mut at_once = Vec::new();
        Decoder::new(options).decode(&both, &mut at_once).unwrap();
        assert!(at_once == found);
        let alone = decode(units(&both)[0], options).1;
        assert_eq!(alone.len(), 1536 * count);
    };
    let (main_gain, half) = (gain(-10.0), gain(-6.0) * std::f32::consts::FRAC_1_SQRT_2);
    let of_five = [
        main_gain,
        main_gain,
        main_gain,
        main_gain,
        gain(-22.0),
        main_gain,
    ];
    mix(EXACT, &of_five, &[0.0, half, half, 0.0, 0.0, 0.0]);
    // In stereo it is a quarter of the way from the middle to the right.
    let options = Options {
        downmix: Downmix::Stereo,
        ..EXACT
    };
    let (sin, cos) = (std::f32::consts::FRAC_PI_2 * 0.75).sin_cos();
    mix(
        options,
        &[main_gain; 2],
        &[gain(-6.0) * cos, gain(-6.0) * sin],
    );
    // What the stream has alone.
    let options = Options {
        associated: Some(1),
        ..EXACT
    };
    assert!(decode(main, options) == decode(main, EXACT));
    if let Some(path) = std::env::var_os("OC_AC3_MIXED") {
        let frames = units(other)
            .into_iter()
            .map(|unit| with_mixing(unit, 0, &fields));
        std::fs::write(path, frames.collect::<Vec<_>>().concat()).unwrap();
    }
}
