//! DTS files through the code behind `ocaudio` and `ocprobe`. The streams come
//! from the writer of the decoder's own tests.

#[allow(dead_code)]
#[path = "../../oc-dts/tests/writer/mod.rs"]
mod writer;

use std::path::PathBuf;

use oc_cli::dts::{describe, find, mp4_samples, Summary};
use oc_dts::{Options, Profile};
use oc_mkv::mux::{mux, MuxSample, MuxTrack};
use writer::{core_frame, lossless_substream, xll_frame, CoreChannel, Random, Start};

const FRAMES: usize = 5;

fn source(frame: usize) -> Vec<Vec<i32>> {
    let sample = |ch: usize, n: usize| ((n * 7919 + ch * 104_729 + frame * 31) % 16_000_000) as i32;
    (0..6)
        .map(|ch| (0..1024).map(|n| sample(ch, n) - 8_000_000).collect())
        .collect()
}

fn lossless_units(rate: u32) -> Vec<Vec<u8>> {
    let start = Some(Start {
        buffer: 0,
        delay: 0,
    });
    (0..FRAMES)
        .map(|k| {
            let mut frame = xll_frame(&source(k), 0x3f, 24, rate);
            frame.resize((frame.len() + 3) & !3, 0);
            lossless_substream(&frame, start, 6, 24)
        })
        .collect()
}

fn core_units(count: usize) -> Vec<Vec<u8>> {
    let mut random = Random(9);
    (0..count)
        .map(|_| {
            let front = [(); 2].map(|_| CoreChannel::noise(&mut random, 90));
            core_frame(2, &front, &[0; 8])
        })
        .collect()
}

fn decode(name: &str, file: &[u8], raw: bool) -> Result<(Summary, Vec<u8>), String> {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_file(&path);
    let track = find(file)?.ok_or("not DTS")?;
    let result = track.write(&path, raw, Options::default());
    let written = std::fs::read(&path);
    if result.is_err() {
        assert!(written.is_err(), "an unfinished file is left");
    }
    let written = result.map(|summary| (summary, written.unwrap()));
    let _ = std::fs::remove_file(&path);
    written
}

/// A WAVE file that calls the stream 16-bit stereo PCM, as DTS CDs do.
fn wave(stream: &[u8]) -> Vec<u8> {
    let mut file = oc_wav::pcm_header(2, 48000, 16, 3, stream.len() as u64).unwrap();
    file.extend_from_slice(stream);
    file
}

fn matroska(units: &[Vec<u8>]) -> Vec<u8> {
    let track = MuxTrack {
        number: 1,
        kind: oc_mkv::TrackKind::Audio,
        codec_id: "A_DTS/LOSSLESS",
        codec_private: &[],
        width: 0,
        height: 0,
        sample_rate: 48000.0,
        channels: 6,
        bit_depth: 24,
        default_duration_ns: 0,
    };
    let samples: Vec<_> = units
        .iter()
        .map(|data| MuxSample {
            track_number: 1,
            pts_ns: 0,
            data,
            keyframe: true,
        })
        .collect();
    mux(&[track], &samples)
}

#[test]
fn lossless_files_keep_every_bit() {
    let units = lossless_units(12);
    let mut want = Vec::new();
    for k in 0..FRAMES {
        let planes = source(k);
        for n in 0..1024 {
            // Coded C, L, R, Ls, Rs, LFE; written in the order of WAVE.
            let row = [1, 2, 0, 5, 3, 4].map(|ch| planes[ch][n]);
            oc_wav::pack_pcm(&row, 24, &mut want);
        }
    }
    for (name, container, file) in [
        ("raw", "a raw stream", units.concat()),
        ("wave", "WAVE", wave(&units.concat())),
        ("mkv", "Matroska", matroska(&units)),
    ] {
        assert_eq!(find(&file).unwrap().unwrap().container, container);
        let (summary, out) = decode(name, &file, false).unwrap();
        assert!(summary.info.lossless && !summary.info.beyond);
        assert_eq!(summary.info.profile, Profile::MasterAudio);
        assert_eq!((summary.samples, summary.failed), (5120, 0));
        assert_eq!((summary.partial, summary.first_error), (0, None));
        assert_eq!(oc_wav::data_chunk(&out).unwrap(), want, "{name}");
        assert_eq!(oc_wav::Wav::parse(&out).unwrap().channels, 6);
    }
}

#[test]
fn lossy_files_are_16_bit_or_float() {
    let units = core_units(4).concat();
    let (summary, out) = decode("core", &units, false).unwrap();
    assert_eq!(summary.info.to_string(), "DTS, 24 bit, 48000 Hz, 3 ch");
    assert_eq!(oc_wav::data_chunk(&out).unwrap().len(), 4 * 512 * 3 * 2);
    let (_, raw) = decode("float", &units, true).unwrap();
    assert_eq!(raw.len(), 4 * 512 * 3 * 4);
}

#[test]
fn two_bands_make_a_192_khz_file() {
    // Three channels of each band: C, L and R.
    let start = Some(Start {
        buffer: 0,
        delay: 0,
    });
    let unit = |k| lossless_substream(&xll_frame(&source(k), 0x07, 24, 14), start, 3, 24);
    let units: Vec<_> = (0..FRAMES).map(unit).collect();
    let info = describe(units.iter().map(|u| &u[..]), Options::default()).unwrap();
    assert_eq!((info.sample_rate, info.source_rate), (192_000, 192_000));
    let (summary, out) = decode("192", &matroska(&units), false).unwrap();
    assert!(summary.info.lossless && summary.failed == 0);
    assert_eq!(summary.samples, FRAMES as u64 * 2048);
    let wave = oc_wav::Wav::parse(&out).unwrap();
    assert_eq!((wave.channels, wave.sample_rate), (3, 192_000));
    assert_eq!(
        oc_wav::data_chunk(&out).unwrap().len(),
        FRAMES * 2048 * 3 * 3
    );
}

#[test]
fn a_damaged_unit_is_counted_and_the_rest_decodes() {
    let mut units = lossless_units(12);
    let at = units[2].len() / 2;
    units[2].truncate(at);
    let file = matroska(&units);
    let (summary, _) = decode("damaged", &file, false).unwrap();
    assert_eq!((summary.units, summary.failed), (5, 1));
    assert_eq!(summary.samples, 4096);
    assert!(summary.first_error.is_some());
}

#[test]
fn files_without_a_good_unit_leave_no_output() {
    let units: Vec<_> = lossless_units(12)
        .into_iter()
        .map(|unit| unit[..60].to_vec())
        .collect();
    assert!(decode("none", &matroska(&units), false).is_err());
    assert!(decode("empty", &matroska(&[]), false).is_err());
    // Not DTS at all.
    assert!(find(&[]).unwrap().is_none());
    assert!(find(&wave(&[0; 4000])).unwrap().is_none());
    assert!(find(b"RIFF").unwrap().is_none());
}

#[test]
fn mp4_tables_are_checked_against_the_file() {
    let track = |sizes: &[u32], offsets: &[u64]| oc_mp4::Track {
        stsz: sizes.to_vec(),
        stco: offsets.to_vec(),
        stsc: vec![(1, 1, 1)],
        ..Default::default()
    };
    let check = |track: oc_mp4::Track| mp4_samples(&track, 100);
    assert_eq!(
        check(track(&[40, 60], &[0, 40])).unwrap(),
        [(0, 40), (40, 60)]
    );
    assert!(check(track(&[61], &[40]))
        .unwrap_err()
        .contains("past the end"));
    assert!(check(track(&[u32::MAX], &[0])).is_err());
    assert!(check(track(&[1], &[u64::MAX])).is_err());
    assert!(check(track(&[60, 60], &[0, 0]))
        .unwrap_err()
        .contains("larger"));
}

#[test]
fn damaged_files_never_panic() {
    let mut random = Random(77);
    let files = [
        lossless_units(12).concat(),
        matroska(&lossless_units(12)),
        wave(&core_units(6).concat()),
    ];
    for round in 0..150 {
        let mut file = files[round % 3].clone();
        for _ in 0..random.range(1, 8) {
            let at =
                random.next() as usize % file.len().min(if round % 2 == 0 { 400 } else { 1 << 20 });
            file[at] = random.next() as u8;
        }
        if let Ok((summary, out)) = decode("mutated", &file, false) {
            assert!(out.len() as u64 >= summary.samples);
        }
    }
}
