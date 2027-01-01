//! AC-3 and E-AC-3 files through the code behind `ocaudio` and `ocprobe`, with the
//! streams of the decoder's own tests.

use std::io::Cursor;
use std::path::PathBuf;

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
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("ac3_{name}"));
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
        samples: samples.map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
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
    mux(&[track], &units(stream).into_iter().map(sample).collect::<Vec<_>>())
}

#[test]
fn the_same_sound_comes_out_of_every_file() {
    for (stream, id, channels) in [
        (COUPLING, "A_AC3", 6),
        (REAR, "A_EAC3", 8),
        (ONE_BLOCK, "A_EAC3", 6),
    ] {
        let want = decode("raw", stream).unwrap();
        assert_eq!((want.container, want.speakers.len()), ("a raw stream", channels));
        assert!(want.played.is_whole() && want.played.frames > 0);
        assert_eq!(want.samples.len() as u64, want.played.frames * channels as u64);
        // The format tag of AC-3.
        let mut tagged = wave(stream);
        tagged[20..22].copy_from_slice(&0x2000u16.to_le_bytes());
        for (container, file) in [
            ("WAVE", tagged),
            ("a raw stream", swapped(stream)),
            ("WAVE", wave(stream)),
            ("WAVE", spdif(stream)),
            ("Matroska", matroska(id, stream)),
        ] {
            let found = decode("other", &file).unwrap();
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
    for (name, file) in [("raw", damaged.clone()), ("mkv", matroska("A_AC3", &damaged))] {
        let found = decode(name, &file).unwrap();
        assert_eq!((found.played.damaged, found.played.frames), (1, 4 * 1536));
        assert!(!found.played.is_whole());
        let length = 6 * 1536;
        assert!(found.samples[..length] == want[..length]);
        assert!(found.samples[length..2 * length].iter().all(|&sample| sample == 0.0));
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
    let found = decode("cut", &COUPLING[..COUPLING.len() - 9]).unwrap().played;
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
    // A WAVE file has one rate.
    let found = decode("rate", &[COUPLING, QUARTER_RATE].concat()).unwrap();
    assert_eq!((found.played.damaged, found.played.frames), (3, 7 * 1536));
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
    assert_eq!((found.container, found.units, found.samples), ("WAVE", 2, 2 * 1536));
    let unit = found.unit.unwrap();
    assert_eq!((unit.speakers.len(), unit.dependent, unit.others), (8, 1, 0));
    assert!(probe(wave(&[1; 9000])).is_none());
    assert!(probe(b"something else".repeat(100)).is_none());
}
