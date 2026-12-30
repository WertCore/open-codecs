//! ocvp8decode: decode a VP8 stream with oc-vp8, through the
//! oc-codecs registry.
//!
//! Accepts an IVF file (`.ivf`) or an MP4 file with a `vp08` video
//! track, and writes the shown frames as raw planar YUV: one byte per
//! sample at 8 bits. Frame order is display order, exactly as the
//! decoder emits it (hidden altref frames are not emitted).

use std::env;
use std::fs;
use std::io::Write;
use std::process::ExitCode;

use oc_media::{Codec, Frame};

fn usage() -> ExitCode {
    eprintln!("usage: ocvp8decode <input.ivf|input.mp4> <output.yuv> [--frames N]");
    ExitCode::from(2)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("ocvp8decode: {message}");
    ExitCode::FAILURE
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return usage();
    }
    let mut limit = usize::MAX;
    {
        let mut i = 2;
        while i < args.len() {
            match args[i].as_str() {
                "--frames" => {
                    i += 1;
                    if i >= args.len() {
                        return usage();
                    }
                    match args[i].parse::<usize>() {
                        Ok(n) => limit = n,
                        Err(_) => return usage(),
                    }
                }
                _ => return usage(),
            }
            i += 1;
        }
    }

    // Named directly: the registry would link every other codec too.
    let codec = &oc_codecs::vp8::VP8;
    let mut decoder = codec.create();
    let mut frames: Vec<Frame> = Vec::new();

    macro_rules! feed {
        ($unit:expr) => {
            match decoder.decode($unit) {
                Ok(Some(frame)) => frames.push(frame),
                Ok(None) => {}
                Err(error) => return fail(error),
            }
        };
    }

    let data = match fs::read(&args[0]) {
        Ok(data) => data,
        Err(error) => return fail(format!("{}: {error}", args[0])),
    };

    if data.len() >= 8 && &data[4..8] == b"ftyp" {
        let movie = match oc_mp4::open(&args[0]) {
            Ok(movie) => movie,
            Err(error) => return fail(format!("{}: {error}", args[0])),
        };
        let track = match movie.video_track() {
            Some(track) => track.clone(),
            None => return fail("no video track"),
        };
        let entry = match &track.sample_entry {
            Some(entry) => entry.clone(),
            None => return fail("video track has no sample entry"),
        };
        const VP8_FOURCCS: [&[u8; 4]; 2] = [b"vp08", b"VP80"];
        if !VP8_FOURCCS.contains(&&entry.fourcc) {
            return fail(format!(
                "video track is {}, not vp08",
                entry.codec_name()
            ));
        }
        let config = match codec.parse_config(&[]) {
            Ok(config) => config,
            Err(error) => return fail(error),
        };
        let mut file = match fs::File::open(&args[0]) {
            Ok(file) => file,
            Err(error) => return fail(format!("{}: {error}", args[0])),
        };
        for (idx, &(offset, size)) in track.sample_table().iter().enumerate() {
            if frames.len() >= limit {
                break;
            }
            let sample = match oc_mp4::read_at(&mut file, offset, size as usize) {
                Ok(sample) => sample,
                Err(error) => return fail(format!("sample {idx}: {error}")),
            };
            let units = match codec.split(&sample, config.length_size) {
                Some(units) => units,
                None => return fail(format!("sample {idx}: unrecognized VP8 framing")),
            };
            for unit in units {
                feed!(unit);
                if frames.len() >= limit {
                    break;
                }
            }
        }
    } else if data.len() >= 32 && &data[0..4] == b"DKIF" {
        let mut pos = 32usize;
        while pos + 12 <= data.len() {
            let size = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            pos += 12;
            if pos + size > data.len() {
                return fail("truncated IVF frame");
            }
            feed!(&data[pos..pos + size]);
            if frames.len() >= limit {
                break;
            }
            pos += size;
        }
    } else {
        return fail("input is neither an MP4 file nor a VP8 IVF stream");
    }
    for frame in decoder.flush() {
        match frame {
            Ok(frame) => frames.push(frame),
            Err(error) => return fail(error),
        }
    }
    frames.truncate(limit);

    let mut out: Vec<u8> = Vec::new();
    for frame in &frames {
        frame.write_planar(&mut out);
    }

    if let Err(error) = fs::write(&args[1], &out) {
        return fail(format!("{}: {error}", args[1]));
    }
    let _ = std::io::stdout().flush();
    println!("wrote {} frames ({} bytes) -> {}", frames.len(), out.len(), args[1]);
    ExitCode::SUCCESS
}
