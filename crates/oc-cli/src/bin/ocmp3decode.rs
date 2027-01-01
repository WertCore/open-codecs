//! ocmp3decode: decode an MP3 file with oc-mp3.
//!
//! Writes a RIFF/WAVE file (16-bit PCM by default, 32-bit float with
//! `--float`) or raw little-endian float samples with `--raw`, which is what
//! the regression suite compares against FFmpeg.
//!
//! The output is trimmed to the encoder's delay and padding when the stream
//! records them, which is what a player does and what FFmpeg emits by default;
//! `--no-trim` keeps the decoder's own pre-roll and tail instead.

use std::env;
use std::fs;
use std::process::ExitCode;

use oc_cli::new_file;

fn usage() -> ExitCode {
    eprintln!(
        "usage: ocmp3decode <input.mp3> <output.wav|output.f32> [--float] [--raw] [--no-trim]"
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
    let mut trim = true;
    for arg in &args[2..] {
        match arg.as_str() {
            "--float" => float = true,
            "--raw" => raw = true,
            "--no-trim" => trim = false,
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
    let pcm = match oc_mp3::decode(&data) {
        Ok(pcm) => pcm,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let samples = if trim { pcm.trimmed() } else { &pcm.samples[..] };
    let frames = if pcm.channels == 0 {
        0
    } else {
        samples.len() / pcm.channels
    };
    if frames == 0 {
        eprintln!("{}: no sound could be decoded", args[0]);
        return ExitCode::FAILURE;
    }
    eprintln!(
        "{}: {} Hz, {} channel(s), {} samples, {:.3} s{}",
        args[0],
        pcm.sample_rate,
        pcm.channels,
        frames,
        if pcm.sample_rate == 0 {
            0.0
        } else {
            frames as f64 / pcm.sample_rate as f64
        },
        match pcm.gapless {
            Some(g) if trim => format!(
                " (trimmed {} + {})",
                g.skip_start(),
                g.skip_end()
            ),
            Some(g) => format!(" (gapless {} + {})", g.skip_start(), g.skip_end()),
            None => String::new(),
        }
    );

    let bytes = if raw || float {
        let mut out = Vec::with_capacity(samples.len() * 4);
        for sample in samples {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    } else {
        wav_16(samples, &pcm)
    };
    if let Err(error) = new_file::write(&args[1], &bytes) {
        eprintln!("{}: {error}", args[1]);
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn wav_16(samples: &[f32], pcm: &oc_mp3::Pcm) -> Vec<u8> {
    let channels = pcm.channels as u16;
    let sample_rate = pcm.sample_rate;
    let block_align = channels * 2;
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * block_align as u32).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}
