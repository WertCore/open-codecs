//! ocaudio: decode an AAC (ADTS, MP4, Matroska, AVI or MPEG-TS), MP3 (raw, MP4,
//! Matroska, AVI or MPEG-TS), Vorbis (Ogg or Matroska), Opus (Ogg, MP4, Matroska,
//! CAF or MPEG-TS), Apple Lossless (MP4,
//! QuickTime, Matroska or CAF), DTS (raw, `.dtshd`, WAVE, MP4, Matroska or
//! MPEG-TS), FLAC (raw, Ogg, MP4, Matroska, CAF, WAVE or AVI), PCM AVI or CAF, or
//! WAVE file to WAVE or float PCM.
//!
//! The output is a canonical 16-bit PCM RIFF/WAVE file by default, except that
//! FLAC, Apple Lossless, DTS-HD Master Audio and integers in CAF files keep their bit
//! depth and every sample its exact value.  With `--raw` the interleaved `f32` samples are written
//! little-endian instead, which is what the regression suite compares against
//! FFmpeg.
//!
//! `--start` and `--length` take a part of the sound.  Where the format changes, as it
//! can in FLAC, the sound goes on in another file, `name.part2.wav`.
//!
//! A damaged packet becomes silence of its length, and of a file that was cut off
//! the whole packets are decoded.  Both are reported, and then the exit code is 3.
//!
//! `--r128 track` or `album` makes Opus of Ogg files as loud as its tags say, on top of
//! the gain in its header.
//!
//! `--core` decodes only the core of DTS, as the first decoders did.

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use oc_cli::output::check_paths;
use oc_cli::sound::{part_path, Codec, Track};
use oc_opus::Loudness;

fn usage() -> ExitCode {
    eprintln!("usage: ocaudio <input.aac|input.flac|input.mp4|input.m4a|input.caf|input.mkv|input.avi|input.ts|input.ogg|input.opus|input.dts|input.wav> <output.wav|output.f32> [--raw] [--core] [--r128 track|album] [--start <seconds>] [--length <seconds>]");
    eprintln!("Where the format of the sound changes, it goes on in output.part2.wav and so on, which must not exist.");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return usage();
    }
    let mut raw = false;
    let mut dts = oc_dts::Options::default();
    let mut loudness = None;
    let mut part = Part::default();
    let mut options = args[2..].iter();
    while let Some(arg) = options.next() {
        let seconds = |value: Option<&String>| {
            let value = value?.parse::<f64>().ok()?;
            (value >= 0.0 && value.is_finite()).then_some(value)
        };
        match arg.as_str() {
            "--raw" => raw = true,
            "--core" => dts.core_only = true,
            "--r128" => match options.next().map(String::as_str) {
                Some("track") => loudness = Some(Loudness::Track),
                Some("album") => loudness = Some(Loudness::Album),
                _ => return usage(),
            },
            "--start" => match seconds(options.next()) {
                Some(start) => part.start = start,
                None => return usage(),
            },
            "--length" => match seconds(options.next()) {
                Some(length) => part.length = Some(length),
                None => return usage(),
            },
            _ => return usage(),
        }
    }

    match convert(&args[0], &args[1], raw, dts, loudness, &part) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            ExitCode::FAILURE
        }
    }
}

/// What to convert of a file, in seconds.
#[derive(Default)]
struct Part {
    start: f64,
    length: Option<f64>,
}

impl Part {
    fn is_all(&self) -> bool {
        self.start == 0.0 && self.length.is_none()
    }
}

const LEFT_OUT: &str = "a part of the file is damaged or missing and was left out";

fn convert(
    input: &str,
    output: &str,
    raw: bool,
    dts: oc_dts::Options,
    loudness: Option<Loudness>,
    part: &Part,
) -> Result<ExitCode, String> {
    check_paths(input, output)?;
    let file = fs::File::open(input).map_err(|error| error.to_string())?;
    let track = oc_cli::sound::open_with(Box::new(file), dts)?;
    let mut track = track.ok_or("no sound of a format that can be decoded")?;
    if !part.is_all() {
        let samples = |seconds: f64| (seconds * f64::from(track.sample_rate)).round() as u64;
        let (start, length) = (samples(part.start), part.length.map(samples));
        track.cut(start, length);
    }
    if let (Codec::Opus(opus), Some(loudness)) = (&mut track.codec, loudness) {
        opus.set_loudness(loudness);
    }
    write(track, input, output, raw, loudness.is_some())
}

/// Writes a track that is decoded packet by packet, and says what became of it.
fn write(
    mut track: Track,
    input: &str,
    output: &str,
    raw: bool,
    with_gain: bool,
) -> Result<ExitCode, String> {
    let played = track.write(Path::new(output), raw)?;
    eprintln!(
        "{input}: {} in {}, {} Hz, {} channel(s), {} frames",
        track.codec.name(),
        track.container,
        track.sample_rate,
        track.channels,
        played.frames
    );
    if let Codec::Dts(dts) = &track.codec {
        for note in dts.notes() {
            eprintln!("{input}: {note}");
        }
    }
    if with_gain {
        let gain = match &track.codec {
            Codec::Opus(opus) => opus.found_gain(),
            _ => None,
        };
        match gain {
            Some(gain) => eprintln!("{input}: louder by {gain:.2} dB, as its R128 tag says"),
            None => eprintln!("{input}: has no R128 gain for Opus, so the sound is as it was"),
        }
    }
    if let Some(error) = &played.first_error {
        match played.damaged {
            0 => eprintln!("{input}: what could not be decoded is {error}"),
            n => eprintln!("{input}: {n} damaged packet(s) became silence, the first is {error}"),
        }
    }
    if played.missing > 0 {
        let count = played.missing;
        eprintln!("{input}: the file was cut off, {count} packet(s) are missing at the end");
    }
    if played.left_out {
        eprintln!("{input}: {LEFT_OUT}");
    }
    if played.parts > 1 {
        let last = part_path(Path::new(output), played.parts);
        eprintln!(
            "{input}: the format changes, so there are {} files, up to {}",
            played.parts,
            last.display()
        );
    }
    match played.checksum {
        Some(true) => eprintln!("{input}: the samples have the MD5 sum that the file says"),
        Some(false) => eprintln!("{input}: the samples do not have the MD5 sum that the file says"),
        None => {}
    }
    Ok(match played.is_whole() {
        true => ExitCode::SUCCESS,
        false => ExitCode::from(3),
    })
}
