//! ocaudio: decode an AAC (ADTS) or WAVE file to WAVE or raw float PCM.
//!
//! The output is a canonical 16-bit PCM RIFF/WAVE file by default.  With
//! `--raw` the interleaved `f32` samples are written little-endian instead,
//! which is what the regression suite compares against FFmpeg.

use std::env;
use std::fs;
use std::process::ExitCode;

use oc_aac::{AdtsReader, Decoder};
use oc_wav::{Format, Wav};

fn usage() -> ExitCode {
    eprintln!("usage: ocaudio <input.aac|input.wav> <output.wav|output.f32> [--raw]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return usage();
    }
    let mut raw = false;
    for arg in &args[2..] {
        match arg.as_str() {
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
    let wav = match decode(&data) {
        Ok(wav) => wav,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "{}: {} Hz, {} channel(s), {} frames, {:?}",
        args[0],
        wav.sample_rate,
        wav.channels,
        wav.frames(),
        wav.format
    );

    let bytes = if raw {
        let mut out = Vec::with_capacity(wav.samples.len() * 4);
        for sample in &wav.samples {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    } else {
        wav.to_pcm16_bytes()
    };
    if let Err(error) = fs::write(&args[1], &bytes) {
        eprintln!("{}: {error}", args[1]);
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn decode(data: &[u8]) -> Result<Wav, String> {
    if data.len() >= 12 && &data[0..4] == b"RIFF" {
        return Wav::parse(data).map_err(|error| error.to_string());
    }
    decode_adts(data)
}

fn decode_adts(data: &[u8]) -> Result<Wav, String> {
    let mut reader = AdtsReader::new(data);
    let mut decoder: Option<Decoder> = None;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut samples: Vec<f32> = Vec::new();
    let mut frames = 0usize;
    while let Some(frame) = reader.next_frame() {
        let (payload, header) = frame.map_err(|error| error.to_string())?;
        if decoder.is_none() {
            decoder = Some(Decoder::new(header.config).map_err(|error| error.to_string())?);
            channels = header.config.channels as u16;
            sample_rate = header.config.sample_rate;
        }
        let decoder = decoder.as_mut().unwrap();
        decoder
            .decode_frame(payload, &mut samples)
            .map_err(|error| error.to_string())?;
        frames += 1;
    }
    if decoder.is_none() {
        return Err("no ADTS frames found".to_string());
    }
    eprintln!("decoded {frames} ADTS frame(s)");
    Ok(Wav {
        channels,
        sample_rate,
        format: Format::F32,
        samples,
    })
}