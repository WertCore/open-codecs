//! ocvorbisdecode: decode an Ogg/Vorbis file with oc-vorbis.
//!
//! Writes a RIFF/WAVE file (16-bit PCM by default, 32-bit float with
//! `--float`) or raw little-endian float samples with `--raw`, which is
//! what the regression suite compares against FFmpeg.  The output is
//! trimmed to the final granule position, as a player emits it.

use std::env;
use std::fs;
use std::process::ExitCode;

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
    let bytes = if raw || float {
        let mut out = Vec::with_capacity(ordered.len() * 4);
        for sample in &ordered {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    } else {
        wav_16(&ordered, &pcm)
    };
    if let Err(error) = fs::write(&args[1], &bytes) {
        eprintln!("{}: {error}", args[1]);
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn wav_16(samples: &[f32], pcm: &oc_vorbis::Pcm) -> Vec<u8> {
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
