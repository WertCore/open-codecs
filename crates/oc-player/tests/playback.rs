//! What a player shows must not depend on its threads, on seeks or on damage
//! to other pictures. `tests/playback.ps1` compares the same with FFmpeg.

use oc_player::{Player, Result, VideoFrame};

const CLIPS: [&str; 5] = [
    "av1.mp4",
    "avc.mp4",
    "hevc_open_gop.mp4",
    "vp8.webm",
    "vp9.webm",
];

/// Every clip has as many frames, ten per second, and a keyframe every eight.
const FRAMES: usize = 24;

fn clip(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(path).unwrap()
}

fn open(name: &str, threads: usize) -> Player {
    Player::from_bytes_with_threads(clip(name), threads).unwrap()
}

/// Time and samples.
type Shown = (i64, Vec<u8>);

fn shown(frame: VideoFrame) -> Shown {
    (frame.pts_ns, frame.to_planar())
}

fn rest(player: &mut Player) -> Vec<Shown> {
    let next = || player.next_video_frame().unwrap().map(shown);
    std::iter::from_fn(next).collect()
}

#[test]
fn frames_and_times_are_the_same_with_any_number_of_threads() {
    for name in CLIPS {
        let one = rest(&mut open(name, 1));
        assert_eq!(one.len(), FRAMES, "{name}");
        for (i, (pts_ns, samples)) in one.iter().enumerate() {
            // Matroska rounds to milliseconds.
            let off = pts_ns - i as i64 * 100_000_000;
            assert!(off.abs() <= 1_000_000, "{name}: frame {i} at {pts_ns}");
            assert_eq!(samples.len(), 96 * 64 * 3 / 2, "{name}");
        }
        for threads in [2, 8] {
            let mut player = open(name, threads);
            assert!(rest(&mut player) == one, "{name} with {threads} threads");
            assert_eq!(player.lost_pictures(), 0, "{name}");
        }
    }
}

#[test]
fn a_seek_goes_to_the_frame_at_that_time() {
    for name in CLIPS {
        let all = rest(&mut open(name, 1));
        for threads in [1, 3] {
            let mut player = open(name, threads);
            // Back and forth, and to the start and the end.
            for i in [13, 5, 23, 0, 8, 7, 16, 15] {
                player.seek(all[i].0).unwrap();
                for (k, wanted) in all[i..].iter().enumerate().take(3) {
                    let frame = player.next_video_frame().unwrap().map(shown);
                    let same = frame.as_ref() == Some(wanted);
                    assert!(same, "{name}: {k} after a seek to {i}, {threads} threads");
                }
            }
            assert_eq!(player.lost_pictures(), 0, "{name}");
            player.seek(all[FRAMES - 1].0 + 1).unwrap();
            assert!(player.next_video_frame().unwrap().is_none(), "{name}");
        }
    }
}

#[test]
fn threads_can_change_between_any_two_frames() {
    for name in CLIPS {
        let all = rest(&mut open(name, 1));
        for at in [0, 1, 6, 11, FRAMES] {
            let mut player = open(name, 1);
            for wanted in &all[..at] {
                let frame = player.next_video_frame().unwrap().map(shown);
                assert!(frame.as_ref() == Some(wanted), "{name}");
            }
            player.set_threads(4).unwrap();
            assert!(rest(&mut player) == all[at..], "{name} after {at} frames");
        }
    }
}

/// Damages the last bytes of a sample of an MP4 file.
fn damaged(name: &str, sample: usize) -> Vec<u8> {
    let mut data = clip(name);
    let movie = oc_mp4::parse(&data).unwrap();
    let (offset, size) = movie.video_track().unwrap().sample_table()[sample];
    let end = offset as usize + size as usize;
    data[end - size as usize / 2..end].fill(0xff);
    data
}

#[test]
fn playback_goes_on_after_a_damaged_picture() {
    for name in ["av1.mp4", "avc.mp4", "hevc_open_gop.mp4"] {
        let all = rest(&mut open(name, 1));
        for threads in [1, 4] {
            // The second keyframe is a while after it.
            let data = damaged(name, 1);
            let mut player = Player::from_bytes_with_threads(data, threads).unwrap();
            let frames = rest(&mut player);
            assert!(player.lost_pictures() > 0, "{name}");
            assert!(frames.len() < FRAMES, "{name}");
            // Later frames are all there, at their own times.
            let after = |frames: &[Shown]| -> Vec<Shown> {
                let late = frames.iter().filter(|(pts_ns, _)| *pts_ns >= 1_600_000_000);
                late.cloned().collect()
            };
            assert_eq!(after(&all).len(), 8);
            assert!(after(&frames) == after(&all), "{name} with {threads} threads");
        }
    }
}

#[test]
fn damage_anywhere_does_not_panic() {
    for name in CLIPS.into_iter().chain(["aac.mp4", "mp3.mp4", "alac.m4a", "alac.mkv"]) {
        let data = clip(name);
        for at in (0..data.len()).step_by(data.len() / 60) {
            let mut data = data.clone();
            data[at] ^= 0x55;
            let threads = 1 + at % 3;
            // Whether there is anything to see depends on the place.
            let Ok(mut player) = Player::from_bytes_with_threads(data, threads) else {
                continue;
            };
            while let Ok(Some(_)) = player.next_video_frame() {}
            while let Ok(Some(_)) = player.next_audio(4096) {}
        }
    }
}

#[test]
fn damaged_audio_is_silent_for_as_long() {
    let all = |data: Vec<u8>| {
        let mut player = Player::from_bytes(data).unwrap();
        let next = || player.next_audio(1000).unwrap().map(|chunk| chunk.samples);
        let samples = std::iter::from_fn(next).flatten().collect::<Vec<f32>>();
        (samples, player.lost_audio())
    };
    for name in ["aac.mp4", "mp3.mp4", "alac.m4a"] {
        let mut data = clip(name);
        let (good, lost) = all(data.clone());
        assert!(good.len() > 20_000 && lost == 0, "{name}");
        let movie = oc_mp4::parse(&data).unwrap();
        let table = movie.audio_track().unwrap().sample_table();
        // The first of ALAC, which has few.
        let (offset, size) = table[5.min(table.len() / 8)];
        data[offset as usize..][..size as usize].fill(0xff);
        let (damaged, lost) = all(data);
        assert_eq!((damaged.len(), lost), (good.len(), 1), "{name}");
        // Frames overlap, and those of MP3 borrow bits, but not for long.
        assert!(damaged[15_000..] == good[15_000..], "{name}");
    }
}

fn sound(player: &mut Player) -> Vec<f32> {
    let next = || player.next_audio(1000).unwrap().map(|chunk| chunk.samples);
    std::iter::from_fn(next).flatten().collect()
}

#[test]
fn sound_after_a_seek_is_that_from_the_start() {
    for name in ["aac.mp4", "mp3.mp4", "mp3.mkv", "alac.m4a", "alac.mkv", "pcm.wav"] {
        let mut player = open(name, 1);
        let info = player.info().audio.clone().unwrap();
        let channels = usize::from(info.channels);
        let all = sound(&mut player);
        assert!(all.len() > 20_000, "{name}");
        let length = (all.len() / channels * 1000 / info.sample_rate as usize) as i64;
        for percent in [90, 10, 1, 50, 0, 33, 99] {
            let ms = length * percent / 100;
            player.seek(ms * 1_000_000).unwrap();
            let first = player.next_audio(1).unwrap().unwrap();
            let off = first.pts_ns - ms * 1_000_000;
            assert!(off.abs() < 50_000, "{name}: {off} ns from {ms} ms");
            let from = (ms as usize * info.sample_rate as usize + 500) / 1000 * channels;
            assert!(first.samples == all[from..from + channels], "{name} at {ms} ms");
            let rest = sound(&mut player);
            assert_eq!(rest.len(), all.len() - from - channels, "{name} at {ms} ms");
            assert!(rest == all[from + channels..], "{name} at {ms} ms");
        }
        assert_eq!(player.lost_audio(), 0, "{name}");
        player.seek(3_600_000_000_000).unwrap();
        assert!(player.next_audio(1000).unwrap().is_none(), "{name}");
    }
}

/// Sound that stops for a while has to stop here, too, or what follows is early.
#[test]
fn a_gap_in_the_sound_is_silent() {
    let whole = sound(&mut open("mp3.mp4", 1));
    let mut player = open("gap.mkv", 1);
    let rate = player.info().audio.clone().unwrap().sample_rate as usize;
    let all = sound(&mut player);
    // The second half is one second late.
    let late = all.len() - whole.len();
    assert!(late.abs_diff(rate) < rate / 20, "{late}");
    let loud = |samples: &[f32]| samples.iter().any(|s| s.abs() > 0.01);
    assert!(loud(&all[..6000]) && loud(&all[all.len() - 6000..]));
    assert!(!loud(&all[all.len() / 2 - rate / 4..][..rate / 2]));
    for ms in [1300, 700, 100] {
        player.seek(ms * 1_000_000).unwrap();
        assert!(sound(&mut player) == all[ms as usize * rate / 1000..], "{ms} ms");
    }
}

/// The times of a damaged file must not make sound without end.
#[test]
fn an_absurd_gap_is_no_gap() {
    let good = sound(&mut open("aac.mp4", 1));
    let mut data = clip("aac.mp4");
    let at = data.windows(4).position(|word| word == b"stts").unwrap();
    // The box has one run of packets, most likely, and a last short one.
    let entries = u32::from_be_bytes(data[at + 8..at + 12].try_into().unwrap());
    assert!(entries >= 1);
    data[at + 16..at + 20].copy_from_slice(&u32::MAX.to_be_bytes());
    let started = std::time::Instant::now();
    let mut player = Player::from_bytes(data).unwrap();
    let length = sound(&mut player).len();
    assert!(length.abs_diff(good.len()) <= 4096, "{length}, not {}", good.len());
    player.seek(400_000_000).unwrap();
    sound(&mut player);
    assert!(started.elapsed().as_secs() < 5);
}

#[test]
fn a_file_plays_like_its_bytes() {
    for name in CLIPS.into_iter().chain(["aac.mp4", "mp3.mkv", "alac.m4a", "pcm.wav"]) {
        let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
        let file = std::fs::File::open(&path).unwrap();
        let mut bytes = open(name, 1);
        for mut player in [Player::from_file(file, 1).unwrap(), Player::open(&path).unwrap()] {
            assert!(rest(&mut player) == rest(&mut bytes), "{name}");
            assert!(sound(&mut player) == sound(&mut bytes), "{name}");
            bytes = open(name, 1);
        }
    }
}

#[test]
fn lossless_sound_keeps_every_sample() {
    let mut player = open("alac.m4a", 1);
    let info = player.info().audio.clone().unwrap();
    assert_eq!((&info.codec[..], info.sample_rate, info.channels), ("alac", 16_000, 2));
    let samples = sound(&mut player);
    assert_eq!(samples.len(), 2 * 19_200);
    assert!(sound(&mut open("alac.mkv", 1)) == samples);
    // Two tones, as they were written to 16 bits.
    for (n, frame) in samples.chunks(2).enumerate() {
        for (sample, (level, tone)) in frame.iter().zip([(0.4, 440.0), (0.3, 660.0)]) {
            let wave = level * (std::f64::consts::TAU * tone * n as f64 / 16_000.0).sin();
            let sample = f64::from(*sample) * 32_768.0;
            assert!(sample.fract() == 0.0 && (sample - wave * 32_768.0).abs() <= 1.0, "{n}");
        }
    }
}

/// The frames have no first bytes and are compressed, and so is the cookie.
#[test]
fn packed_frames_of_matroska_play() {
    let mut data = clip("packed.mkv");
    let samples = sound(&mut Player::from_bytes(data.clone()).unwrap());
    assert_eq!(samples.len(), 2 * 4410);
    let loud = samples.iter().filter(|sample| sample.abs() > 0.01).count();
    assert!(loud > 4000, "{loud}");
    // The first `ContentCompAlgo`, now bzlib.
    let at = data.windows(2).position(|id| id == [0x42, 0x54]).unwrap();
    assert_eq!(data[at + 10], 3);
    data[at + 10] = 1;
    let error = Player::from_bytes(data).err().unwrap();
    assert!(error.0.contains("bzlib"), "{error}");
}

#[test]
fn a_video_with_unknown_sound_plays_without_it() {
    let mut data = clip("both.mp4");
    let mut player = Player::from_bytes(data.clone()).unwrap();
    assert!(player.has_audio() && player.audio_problem().is_none());
    let frames = rest(&mut player);
    assert!(!frames.is_empty());

    let at = data.windows(4).position(|word| word == b"mp4a").unwrap();
    data[at..at + 4].copy_from_slice(b"what");
    let at = data.windows(4).position(|word| word == b"esds").unwrap();
    data[at..at + 4].copy_from_slice(b"free");
    let mut player = Player::from_bytes(data).unwrap();
    assert!(!player.has_audio() && player.info().audio.is_none());
    assert!(player.audio_problem().unwrap().contains("what"));
    assert!(rest(&mut player) == frames);
    assert!(player.next_audio(1000).unwrap().is_none());
}

#[test]
fn he_aac_plays_without_its_highest_tones() {
    let mut player = open("he_aac.m4a", 1);
    let info = player.info().audio.clone().unwrap();
    assert_eq!((info.sample_rate, info.channels), (16_000, 2));
    let samples = sound(&mut player);
    assert_eq!(player.lost_audio(), 0);
    // One second of a tone of 440 Hz.
    let left: Vec<f32> = samples.iter().copied().step_by(2).collect();
    assert!((16_000..=19_456).contains(&left.len()), "{}", left.len());
    let crossings = left[4000..12_000].windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
    let expected = 8000 * 440 / 16_000;
    assert!(crossings.abs_diff(expected) <= 2, "{crossings}, not {expected}");
}

#[test]
fn a_file_without_any_picture_is_an_error() {
    let mut data = clip("avc.mp4");
    let movie = oc_mp4::parse(&data).unwrap();
    for (offset, size) in movie.video_track().unwrap().sample_table() {
        // Behind the length and the header of the first unit.
        data[offset as usize + 5..][..size as usize - 5].fill(0xff);
    }
    for threads in [1, 4] {
        let mut player = Player::from_bytes_with_threads(data.clone(), threads).unwrap();
        let next: Result<_> = player.next_video_frame();
        assert!(next.is_err());
    }
}
