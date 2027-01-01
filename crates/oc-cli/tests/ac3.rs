//! AC-3 and E-AC-3 files through the code behind `ocaudio` and `ocprobe`, with the
//! streams of the decoder's own tests.

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use oc_ac3::stream::{find_unit, Found};
use oc_ac3::{Downmix, Speaker};
use oc_cli::sound::{self, Codec, Options, Played, Track};
use oc_mkv::mux::{mux, MuxSample, MuxTrack};

const COUPLING: &[u8] = include_bytes!("../../oc-ac3/tests/data/coupling.ac3");
const STEREO: &[u8] = include_bytes!("../../oc-ac3/tests/data/dual_mono.ac3");
const QUARTER_RATE: &[u8] = include_bytes!("../../oc-ac3/tests/data/version_10.ac3");
const REAR: &[u8] = include_bytes!("../../oc-ac3/tests/data/rear_7_1.ec3");
const ONE_BLOCK: &[u8] = include_bytes!("../../oc-ac3/tests/data/blocks_1.ec3");

fn units(mut data: &[u8]) -> Vec<&[u8]> {
    let mut units = Vec::new();
    while let Found::Unit(unit) = find_unit(data, true) {
        units.push(&data[unit.start..unit.end]);
        data = &data[unit.end..];
    }
    units
}

fn open(file: &[u8], options: Options) -> Result<Track, String> {
    let track = sound::open_with(Box::new(Cursor::new(file.to_vec())), options)?;
    track.ok_or("not AC-3".into())
}

struct Written {
    container: &'static str,
    speakers: Vec<Speaker>,
    played: Played,
    samples: Vec<f32>,
}

fn write(name: &str, mut track: Track) -> Result<Written, String> {
    // The tests run at the same time.
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let number = COUNT.fetch_add(1, Ordering::Relaxed);
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("ac3_{name}_{number}"));
    let played = track.write(&path, true)?;
    let Codec::Ac3(ac3) = track.codec else {
        panic!("another codec");
    };
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let samples = bytes.chunks_exact(4);
    Ok(Written {
        container: track.container,
        speakers: ac3.info.speakers,
        played,
        samples: samples
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    })
}

fn decode(name: &str, file: &[u8]) -> Result<Written, String> {
    write(name, open(file, Options::default())?)
}

fn swapped(data: &[u8]) -> Vec<u8> {
    data.chunks(2).flat_map(|word| [word[1], word[0]]).collect()
}

/// Bursts of IEC 61937: a preamble of four words, a unit, and zeros.
fn spdif(stream: &[u8]) -> Vec<u8> {
    let mut data = Vec::new();
    for unit in units(stream) {
        let start = data.len();
        for word in [0xF872u16, 0x4E1F, 1, 8 * unit.len() as u16] {
            data.extend(word.to_le_bytes());
        }
        data.extend(swapped(unit));
        data.resize(start + 1536 * 4, 0);
    }
    wave(&data)
}

fn wave(data: &[u8]) -> Vec<u8> {
    let mut file = oc_wav::pcm_header(2, 48000, 16, 3, data.len() as u64).unwrap();
    file.extend_from_slice(data);
    file
}

fn matroska(codec_id: &str, stream: &[u8]) -> Vec<u8> {
    matroska_of(codec_id, &units(stream))
}

fn matroska_of(codec_id: &str, packets: &[&[u8]]) -> Vec<u8> {
    let track = MuxTrack {
        number: 1,
        kind: oc_mkv::TrackKind::Audio,
        codec_id,
        codec_private: &[],
        width: 0,
        height: 0,
        sample_rate: 48000.0,
        channels: 6,
        bit_depth: 0,
        default_duration_ns: 0,
    };
    let sample = |data| MuxSample {
        track_number: 1,
        pts_ns: 0,
        data,
        keyframe: true,
    };
    mux(
        &[track],
        &packets.iter().copied().map(sample).collect::<Vec<_>>(),
    )
}

/// A PES packet of a private stream, without a time.
fn pes(payload: &[u8]) -> Vec<u8> {
    let length = (payload.len() + 3) as u16;
    let [high, low] = length.to_be_bytes();
    [&[0, 0, 1, 0xBD, high, low, 0x80, 0, 0], payload].concat()
}

/// A transport stream without tables, whose PES packets start anywhere in a unit.
fn transport(stream: &[u8]) -> Vec<u8> {
    let (mut file, mut counter) = (Vec::new(), 0);
    for payload in stream.chunks(1000) {
        for (n, part) in pes(payload).chunks(184).enumerate() {
            let start = if n == 0 { 0x41 } else { 0x01 };
            let stuffing = 184 - part.len();
            let adaptation = if stuffing > 0 { 0x30 } else { 0x10 };
            file.extend([0x47, start, 0, adaptation | counter]);
            if stuffing > 0 {
                file.push(stuffing as u8 - 1);
                file.extend([0].iter().take(stuffing - 1));
                file.extend(vec![0xff; stuffing.saturating_sub(2)]);
            }
            file.extend(part);
            counter = (counter + 1) & 15;
        }
    }
    file
}

/// As on a DVD: each pack has one packet, of which the first byte is the stream.
fn program(stream: &[u8]) -> Vec<u8> {
    let mut file = Vec::new();
    for payload in stream.chunks(1000) {
        file.extend([0, 0, 1, 0xBA, 0x44, 0, 4, 0, 4, 1, 1, 1, 1, 0xF8]);
        file.extend(pes(&[&[0x80, 1, 0, 1], payload].concat()));
    }
    file.extend([0, 0, 1, 0xB9]);
    file
}

fn avi(stream: &[u8]) -> Vec<u8> {
    let chunk = |id: &[u8], data: &[u8]| {
        let size = (data.len() as u32).to_le_bytes();
        [id, &size[..], data, &[0][..data.len() % 2]].concat()
    };
    let mut header = [0; 56];
    header[..4].copy_from_slice(b"auds");
    // One byte is a sample, as many as there are in a second.
    header[20..24].copy_from_slice(&1u32.to_le_bytes());
    header[24..28].copy_from_slice(&56000u32.to_le_bytes());
    header[44..48].copy_from_slice(&1u32.to_le_bytes());
    let mut format = [0; 18];
    format[..2].copy_from_slice(&0x2000u16.to_le_bytes());
    format[2] = 6;
    format[4..8].copy_from_slice(&48000u32.to_le_bytes());
    format[12] = 1;
    let strl = [
        &b"strl"[..],
        &chunk(b"strh", &header),
        &chunk(b"strf", &format),
    ]
    .concat();
    let mut main = [0; 56];
    main[24] = 1;
    let hdrl = [&b"hdrl"[..], &chunk(b"avih", &main), &chunk(b"LIST", &strl)].concat();
    let parts = stream.chunks(777).flat_map(|part| chunk(b"00wb", part));
    let movi: Vec<u8> = b"movi".iter().copied().chain(parts).collect();
    let riff = [&b"AVI "[..], &chunk(b"LIST", &hdrl), &chunk(b"LIST", &movi)].concat();
    chunk(b"RIFF", &riff)
}

#[test]
fn the_same_sound_comes_out_of_every_file() {
    for (stream, id, channels) in [
        (COUPLING, "A_AC3", 6),
        (REAR, "A_EAC3", 8),
        (ONE_BLOCK, "A_EAC3", 6),
    ] {
        let want = decode("raw", stream).unwrap();
        assert_eq!(
            (want.container, want.speakers.len()),
            ("a raw stream", channels)
        );
        assert!(want.played.is_whole() && want.played.frames > 0);
        assert_eq!(
            want.samples.len() as u64,
            want.played.frames * channels as u64
        );
        // The format tag of AC-3.
        let mut tagged = wave(stream);
        tagged[20..22].copy_from_slice(&0x2000u16.to_le_bytes());
        for (container, file) in [
            ("WAVE", tagged),
            ("a raw stream", swapped(stream)),
            ("WAVE", wave(stream)),
            ("WAVE", spdif(stream)),
            ("Matroska", matroska(id, stream)),
            ("MPEG-TS", transport(stream)),
            ("an MPEG program stream", program(stream)),
            ("AVI", avi(stream)),
        ] {
            let found = decode("other", &file).unwrap_or_else(|e| panic!("{container} {id}: {e}"));
            assert_eq!(found.container, container);
            assert!(found.played.is_whole(), "{container}");
            assert!(found.samples == want.samples, "{container}");
        }
    }
}

#[test]
fn damaged_units_are_silent_and_counted() {
    let want = decode("sound", COUPLING).unwrap().samples;
    let unit = units(COUPLING)[0].len();
    let mut damaged = COUPLING.to_vec();
    damaged[unit + 500] ^= 1;
    for (name, file) in [
        ("raw", damaged.clone()),
        ("mkv", matroska("A_AC3", &damaged)),
    ] {
        let found = decode(name, &file).unwrap();
        assert_eq!((found.played.damaged, found.played.frames), (1, 4 * 1536));
        assert!(!found.played.is_whole());
        let length = 6 * 1536;
        assert!(found.samples[..length] == want[..length]);
        assert!(found.samples[length..2 * length]
            .iter()
            .all(|&sample| sample == 0.0));
        assert!(found.samples[3 * length..] == want[3 * length..]);
    }
    let options = Options {
        ac3: oc_ac3::Options {
            verify: false,
            ..Default::default()
        },
        ..Options::default()
    };
    let ignored = write("ignored", open(&damaged, options).unwrap());
    assert_eq!(ignored.unwrap().played.damaged, 0);
}

#[test]
fn cut_files_play_what_is_there() {
    let found = decode("cut", &COUPLING[..COUPLING.len() - 9])
        .unwrap()
        .played;
    assert_eq!((found.frames, found.missing), (3 * 1536, 1));
    let late = decode("late", &COUPLING[100..]).unwrap().played;
    assert!(late.left_out && late.frames == 3 * 1536);
}

#[test]
fn a_change_of_channels_is_mixed_for_those_of_the_track() {
    // Three units with two channels after four with six.
    let stream = [COUPLING, STEREO].concat();
    let found = decode("change", &stream).unwrap();
    assert_eq!((found.speakers.len(), found.played.frames), (6, 7 * 1536));
    let tail = &found.samples[4 * 1536 * 6..];
    assert!(tail.chunks(6).all(|frame| frame[2..] == [0.0; 4]));
    assert!(tail.iter().any(|&sample| sample != 0.0));
}

#[test]
fn stereo_comes_out_if_wanted() {
    for downmix in [Downmix::Auto, Downmix::Stereo, Downmix::Matrix] {
        let ac3 = oc_ac3::Options {
            downmix,
            ..Default::default()
        };
        let options = Options {
            ac3,
            ..Options::default()
        };
        let found = write("stereo", open(REAR, options).unwrap()).unwrap();
        assert_eq!(found.speakers, [Speaker::Left, Speaker::Right]);
        assert_eq!(found.samples.len() as u64, 2 * found.played.frames);
    }
}

#[test]
fn a_probe_says_what_a_file_is() {
    let probe = |file: Vec<u8>| sound::probe_ac3(Box::new(Cursor::new(file))).unwrap();
    let found = probe(spdif(REAR)).unwrap();
    assert_eq!(
        (found.container, found.units, found.samples),
        ("WAVE", 2, 2 * 1536)
    );
    let unit = found.unit.unwrap();
    assert_eq!(
        (unit.speakers.len(), unit.dependent, unit.others),
        (8, 1, 0)
    );
    assert!(probe(wave(&[1; 9000])).is_none());
    assert!(probe(b"something else".repeat(100)).is_none());
}

#[test]
fn the_silence_of_damage_is_as_long_as_a_unit() {
    // A packet with a second of frames, and then many that are damaged.
    let long = ONE_BLOCK.repeat(15);
    let bad = [0x0b; 100];
    let mut packets = vec![&long[..]];
    packets.extend([&bad[..]; 90]);
    let track = open(&matroska_of("A_EAC3", &packets), Options::default()).unwrap();
    let played = write("long", track).unwrap().played;
    assert_eq!((played.good, played.damaged), (1, 90), "{played:?}");
    assert!(played.frames <= 180 * 256 + 90 * 1536, "{}", played.frames);
    // Frames of 8 bytes that say they have sound.
    let tiny = [0x0b, 0x77, 0, 3, 0x3f, 0x80, 0, 0].repeat(50_000);
    assert!(decode("tiny", &matroska_of("A_EAC3", &[&tiny[..]])).is_err());
    let too_long = COUPLING.repeat(20);
    let error = decode("too_long", &matroska_of("A_AC3", &[&too_long[..]]));
    assert!(error.err().unwrap().contains("more than a second"));
}

#[test]
fn another_sample_rate_is_another_file() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("ac3_rates.wav");
    let second = sound::part_path(&path, 2);
    let _ = std::fs::remove_file(&second);
    let file = [COUPLING, QUARTER_RATE, QUARTER_RATE].concat();
    let played = open(&file, Options::default()).unwrap().write(&path, false);
    let played = played.unwrap();
    assert!(played.is_whole());
    assert_eq!((played.frames, played.parts), (10 * 1536, 2));
    for (path, rate, channels, frames) in [(&path, 48000, 6, 4), (&second, 12000, 1, 6)] {
        let mut file = std::fs::File::open(path).unwrap();
        let index = oc_wav::Index::open(&mut file).unwrap();
        assert_eq!((index.sample_rate, index.channels), (rate, channels));
        assert_eq!(index.data.1, frames * 1536 * 2 * u64::from(channels));
        std::fs::remove_file(path).unwrap();
    }
}
