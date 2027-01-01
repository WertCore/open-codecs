//! DTS files through the code behind `ocaudio` and `ocprobe`. The streams come
//! from the writer of the decoder's own tests.

#[allow(dead_code)]
#[path = "../../oc-dts/tests/writer/mod.rs"]
mod writer;

use std::path::PathBuf;

use oc_cli::dts::{asset_name, describe, Info};
use oc_cli::sound::{self, Codec, Played, Track};
use oc_dts::{Options, Profile};
use oc_mkv::mux::{mux, MuxSample, MuxTrack};
use writer::{
    core_frame, lossless_substream, substream, xll_frame, AssetSpec, CoreChannel, Random, Start,
};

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

fn open(file: &[u8]) -> Result<Option<Track>, String> {
    sound::open(Box::new(std::io::Cursor::new(file.to_vec())))
}

/// An older file at the place of the output.
const OLD: &[u8] = b"something from before";

/// What became of a file, what it is, and what was written. A run without any
/// sound has to leave the older file as it was.
fn decode(name: &str, file: &[u8], raw: bool) -> Result<(Played, Info, Vec<u8>), String> {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, OLD).unwrap();
    let result = open(file).and_then(|track| {
        let mut track = track.ok_or("not DTS")?;
        let played = track.write(&path, raw)?;
        match track.codec {
            Codec::Dts(dts) => Ok((played, dts.info)),
            _ => Err("another codec".into()),
        }
    });
    let written = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    if result.as_ref().is_err_and(|e| !e.contains("before that")) {
        assert_eq!(written, OLD);
    }
    result.map(|(played, info)| (played, info, written))
}

/// The samples of a WAVE file.
fn samples(file: &[u8]) -> &[u8] {
    let found = oc_wav::find_data(&mut std::io::Cursor::new(file)).unwrap();
    let (offset, length) = found.unwrap();
    assert_eq!(offset + length + length % 2, file.len() as u64);
    &file[offset as usize..][..length as usize]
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

/// The samples of these frames of [`source`] in a file of 24 bits: coded C, L, R,
/// Ls, Rs, LFE, written in the order of WAVE.
fn expected(frames: impl Iterator<Item = Option<usize>>) -> Vec<u8> {
    let mut want = Vec::new();
    for frame in frames {
        let Some(k) = frame else {
            want.resize(want.len() + 1024 * 6 * 3, 0);
            continue;
        };
        let planes = source(k);
        for n in 0..1024 {
            let row = [1, 2, 0, 5, 3, 4].map(|ch: usize| planes[ch][n]);
            oc_wav::pack_pcm(&row, 24, &mut want);
        }
    }
    want
}

#[test]
fn lossless_files_keep_every_bit() {
    let units = lossless_units(12);
    let want = expected((0..FRAMES).map(Some));
    let mut dtshd = b"DTSHDHDR".to_vec();
    dtshd.extend(3u64.to_be_bytes());
    dtshd.extend(b"abcSTRMDATA");
    dtshd.extend((units.concat().len() as u64).to_be_bytes());
    dtshd.extend(units.concat());
    dtshd.extend(b"BUILDVER\0\0\0\0\0\0\0\x01x");
    for (name, container, file) in [
        ("raw", "a raw stream", units.concat()),
        ("dtshd", "a raw stream", dtshd),
        ("wave", "WAVE", wave(&units.concat())),
        ("mkv", "Matroska", matroska(&units)),
    ] {
        assert_eq!(open(&file).unwrap().unwrap().container, container);
        let (played, info, out) = decode(name, &file, false).unwrap();
        assert!(info.lossless && !info.beyond && played.is_whole());
        assert_eq!(info.profile, Profile::MasterAudio);
        assert_eq!((played.frames, played.good), (5120, 5));
        assert_eq!(samples(&out), want, "{name}");
        assert_eq!(oc_wav::Wav::parse(&out).unwrap().channels, 6);
        let found = sound::probe_dts(Box::new(std::io::Cursor::new(file))).unwrap();
        let units = found.map(|found| (found.info.unwrap().channels, found.units));
        assert_eq!(units, (name != "mkv").then_some((6, 5)));
    }
}

#[test]
fn lossy_files_are_16_bit_or_float() {
    let units = core_units(4).concat();
    let (played, info, out) = decode("core", &units, false).unwrap();
    assert!(played.is_whole());
    assert_eq!(info.to_string(), "DTS, 24 bit, 48000 Hz, 3 ch");
    assert_eq!(samples(&out).len(), 4 * 512 * 3 * 2);
    // The header names the speakers: L, R and LFE.
    assert_eq!(out[40..44], [0x0b, 0, 0, 0]);
    let (_, _, raw) = decode("float", &units, true).unwrap();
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
    let (played, info, out) = decode("192", &matroska(&units), false).unwrap();
    assert!(info.lossless && played.is_whole());
    assert_eq!(played.frames, FRAMES as u64 * 2048);
    let wave = oc_wav::Wav::parse(&out).unwrap();
    assert_eq!((wave.channels, wave.sample_rate), (3, 192_000));
    assert_eq!(samples(&out).len(), FRAMES * 2048 * 3 * 3);
}

#[test]
fn one_asset_of_several_or_a_mix_of_them() {
    let film = AssetSpec::new(xll_frame(&source(0), 0x3f, 24, 12), 6, 24);
    let mut comment = AssetSpec::new(xll_frame(&source(1)[..1], 0x01, 24, 12), 1, 24);
    comment.index = 1;
    comment.kind = Some((3, *b"eng"));
    // The film as it is, and the comment 6 dB lower in C.
    let gains = [
        (0, 1),
        (30, 6),
        (2, 2),
        (7, 3),
        (0, 1),
        (61, 6),
        (1, 6),
        (49, 6),
    ];
    comment.mix = Some(gains.to_vec());
    let unit = substream(0, &[film, comment], &[&[0b01], &[0b11]], &[0x0f]);
    let file = [&unit[..]; 3].concat();
    let found = sound::probe_dts(Box::new(std::io::Cursor::new(file.clone()))).unwrap();
    let contents = found.unwrap().info.unwrap().contents;
    assert_eq!(contents.presentations, [vec![0], vec![0, 1]]);
    let name = asset_name(contents.assets[1].as_ref());
    assert_eq!(name, "comments, eng, 1 ch, 48000 Hz, 24 bit");

    for (asset, presentation, channels) in [(0, None, 6), (1, None, 1), (0, Some(1), 6)] {
        let options = Options {
            asset,
            presentation,
            ..Options::default()
        };
        let options = sound::Options {
            dts: options,
            ..sound::Options::default()
        };
        let file = Box::new(std::io::Cursor::new(file.clone()));
        let mut track = sound::open_with(file, options).unwrap().unwrap();
        assert_eq!(track.channels, channels);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("assets");
        let played = track.write(&path, false).unwrap();
        assert_eq!((played.frames, played.is_whole()), (3072, true));
        std::fs::remove_file(&path).unwrap();
        let Codec::Dts(dts) = &track.codec else {
            panic!("another codec");
        };
        assert_eq!(dts.notes().len(), presentation.is_none() as usize);
    }
}

#[test]
fn a_damaged_unit_is_silence_of_its_length() {
    let mut units = lossless_units(12);
    // In the header of the lossless frame, which has a checksum.
    let sync = [0x41, 0xa2, 0x95, 0x47];
    let header = units[2].windows(4).position(|word| word == sync).unwrap();
    units[2][header + 6] ^= 1;
    let want = expected([Some(0), Some(1), None, Some(3), Some(4)].into_iter());
    for (name, file) in [
        ("damaged_mkv", matroska(&units)),
        ("damaged_raw", units.concat()),
        ("damaged_wave", wave(&units.concat())),
    ] {
        let (played, info, out) = decode(name, &file, false).unwrap();
        assert_eq!((played.good, played.damaged, played.missing), (4, 1, 0));
        assert!(!played.is_whole() && !played.left_out && info.lossless);
        assert!(played.first_error.unwrap().starts_with("packet 2: "));
        assert!(samples(&out) == want, "{name}");
    }
}

#[test]
fn lost_sync_is_reported_and_padding_is_not() {
    let units = lossless_units(12);
    // Zeros to a fixed size, as players for PCM get them.
    let padded: Vec<u8> = units
        .iter()
        .flat_map(|unit| [&unit[..], &[0; 999]].concat())
        .collect();
    let (played, _, out) = decode("padded", &wave(&padded), false).unwrap();
    assert!(played.is_whole());
    assert!(samples(&out) == expected((0..FRAMES).map(Some)));
    let mut lost = units.concat();
    let second = units[0].len();
    lost[second..second + 4].fill(1);
    let (played, _, _) = decode("lost", &lost, false).unwrap();
    assert_eq!((played.good, played.damaged, played.left_out), (4, 0, true));
}

#[test]
fn of_a_file_that_was_cut_off_the_whole_units_are_played() {
    let units = lossless_units(12);
    let size = units[0].len();
    let whole = expected([Some(0), Some(1), Some(2)].into_iter());
    for name in ["cut_raw", "cut_wave"] {
        let mut file = units.concat();
        if name == "cut_wave" {
            file = wave(&file);
        }
        let start = file.len() - FRAMES * size;
        for cut in [1, size / 2, size - 4, size] {
            let (played, _, out) = decode(name, &file[..start + 4 * size - cut], false).unwrap();
            assert_eq!(
                played.missing,
                (cut < size) as u64,
                "{name} {cut} {played:?}"
            );
            assert_eq!(played.is_whole(), cut == size);
            assert!(samples(&out) == whole, "{name} {cut}");
        }
    }
}

/// The first unit of a stream may say that its frame is due later.
#[test]
fn units_before_the_first_frame_are_silence_without_being_damaged() {
    let (core, units) = (core_units(1).remove(0), lossless_units(12));
    let file = matroska(&[&[core][..], &units].concat());
    let (played, info, out) = decode("early", &file, false).unwrap();
    assert!(played.is_whole() && !info.lossless);
    assert_eq!(played.frames, 512 + 5120);
    let out = samples(&out);
    assert!(out[..512 * 18].iter().all(|&byte| byte == 0));
    assert!(out[512 * 18..] == expected((0..FRAMES).map(Some)));
    // In the middle it is no longer the sound of this file.
    let late = [&units[..2], &core_units(1), &units[2..]].concat();
    let (played, _, _) = decode("late", &matroska(&late), false).unwrap();
    assert_eq!((played.good, played.damaged), (5, 1));
}

#[test]
fn another_format_goes_on_in_another_file() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("formats.wav");
    let second = sound::part_path(&path, 2);
    let _ = std::fs::remove_file(&second);
    let lossless = lossless_units(12);
    let units = [&lossless[..], &lossless, &core_units(9)].concat();
    let mut track = open(&matroska(&units)).unwrap().unwrap();
    let played = track.write(&path, false).unwrap();
    assert!(played.is_whole());
    assert_eq!((played.parts, played.frames), (2, 10 * 1024 + 9 * 512));
    let first = std::fs::read(&path).unwrap();
    let frames = (0..FRAMES).chain(0..FRAMES);
    assert!(samples(&first) == expected(frames.map(Some)));
    let index = oc_wav::Index::open(&mut std::fs::File::open(&second).unwrap()).unwrap();
    assert_eq!((index.channels, index.data.1), (3, 9 * 512 * 3 * 3));
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_file(&second).unwrap();
}

#[test]
fn files_without_a_good_unit_leave_an_older_one_alone() {
    let units: Vec<_> = lossless_units(12)
        .into_iter()
        .map(|unit| unit[..60].to_vec())
        .collect();
    assert!(decode("none", &matroska(&units), false).is_err());
    assert!(decode("empty", &matroska(&[]), false).is_err());
    assert!(decode("header", b"DTSHDHDR", false).is_err());
    // Not DTS at all.
    assert!(open(&[]).unwrap().is_none());
    let pcm = open(&wave(&[0; 4000])).unwrap().unwrap();
    assert!(matches!(pcm.codec, Codec::Samples(..)));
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
        let most = if round % 2 == 0 { 400 } else { 1 << 20 };
        for _ in 0..random.range(1, 8) {
            let at = random.next() as usize % file.len().min(most);
            file[at] = random.next() as u8;
        }
        if let Ok((played, info, out)) = decode("mutated", &file, false) {
            let frame = info.channels
                * if info.profile == Profile::MasterAudio {
                    3
                } else {
                    2
                };
            assert!(out.len() as u64 >= played.frames * frame as u64 / 2);
        }
    }
}
