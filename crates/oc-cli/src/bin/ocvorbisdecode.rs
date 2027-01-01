//! ocvorbisdecode: decode an Ogg/Vorbis file with oc-vorbis.
//!
//! Writes a RIFF/WAVE file (16-bit PCM by default, 32-bit float with
//! `--float`) or raw little-endian float samples with `--raw`, which is
//! what the regression suite compares against FFmpeg.  The output is
//! trimmed to the final granule position, as a player emits it.

use std::env;
use std::fs;
use std::process::ExitCode;

use oc_cli::new_file;

fn usage() -> ExitCode {
    eprintln!(
        "usage: ocvorbisdecode <input.ogg> <output.wav|output.f32> [--float] [--raw]"
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return usage();
    }
    let mut float = false;
    let mut raw = false;
    for arg in &args[2..] {
        match arg.as_str() {
            "--float" => float = true,
            "--raw" => raw = true,
            _ => return usage(),
        }
    }

    if let Err(error) = new_file::check_paths(&args[0], &args[1]) {
        eprintln!("{}: {error}", args[0]);
        return ExitCode::FAILURE;
    }
    let data = match fs::read(&args[0]) {
        Ok(data) => data,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let pcm = match oc_vorbis::decode_ogg(&data) {
        Ok(pcm) => pcm,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    if pcm.frames() == 0 {
        eprintln!("{}: no sound could be decoded", args[0]);
        return ExitCode::FAILURE;
    }
    eprintln!(
        "{}: {} Hz, {} channel(s), {} samples, {:.3} s, vendor {:?}",
        args[0],
        pcm.sample_rate,
        pcm.channels,
        pcm.frames(),
        if pcm.sample_rate == 0 {
            0.0
        } else {
            pcm.frames() as f64 / pcm.sample_rate as f64
        },
        pcm.vendor
    );
    for comment in &pcm.comments {
        eprintln!("  comment: {comment}");
    }

    // Present channels in WAVE order, as players and WAVE files expect
    // (the crate keeps its samples in Vorbis stream order).
    let ordered = pcm.wave_ordered_samples();
    let wav = oc_wav::Wav::from_float(pcm.channels as u16, pcm.sample_rate, ordered);
    let bytes = if raw {
        let mut out = Vec::with_capacity(wav.samples.len() * 4);
        for sample in &wav.samples {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    } else if float {
        wav.to_bytes()
    } else {
        wav.to_pcm16_bytes()
    };
    if let Err(error) = new_file::write(&args[1], &bytes) {
        eprintln!("{}: {error}", args[1]);
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
