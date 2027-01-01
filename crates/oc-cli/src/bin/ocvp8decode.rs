//! ocvp8decode: decode a VP8 stream with oc-vp8, through the
//! oc-codecs registry.
//!
//! Accepts an IVF file (`.ivf`), an MP4 file with a `vp08` video track,
//! a Matroska file with a `V_VP8` video track, or an AVI file, and writes the shown
//! frames as raw planar YUV: one byte per sample at 8 bits. Frame order
//! is display order, exactly as the decoder emits it (hidden altref
//! frames are not emitted).

use std::env;
use std::fs;
use std::process::ExitCode;

use oc_cli::output::Output;
use oc_media::{fourcc, Codec};

fn usage() -> ExitCode {
    eprintln!("usage: ocvp8decode <input.ivf|input.mp4|input.mkv|input.avi> <output.yuv> [--frames N]");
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
    if let Err(error) = oc_cli::new_file::check_paths(&args[0], &args[1]) {
        return fail(format!("{}: {error}", args[0]));
    }
    let mut output = Output::new(Some(args[1].clone()), limit);

    macro_rules! feed {
        ($unit:expr) => {
            match decoder.decode($unit) {
                Ok(Some(frame)) => {
                    if let Err(error) = output.write(&frame) {
                        return fail(error);
                    }
                }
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
        // Same tags the codec registry claims for VP8.
        if !codec.info().fourccs.contains(&fourcc(&entry.fourcc)) {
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
            if output.full() {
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
                if output.full() {
                    break;
                }
            }
        }
    } else if oc_mkv::is_mkv(&data) {
        let movie = match oc_mkv::Movie::open(&data) {
            Ok(movie) => movie,
            Err(error) => return fail(format!("{}: {error}", args[0])),
        };
        let track = match movie.video_track() {
            Some(track) => track.clone(),
            None => return fail("no video track"),
        };
        if track.codec_id != "V_VP8" {
            return fail(format!("video track is {}, not V_VP8", track.codec_id));
        }
        let tix = match movie.track_index(track.number) {
            Some(i) => i,
            None => return fail("video track missing from track list"),
        };
        let mut frames = match movie.frame_decoder(tix) {
            Ok(frames) => frames,
            Err(error) => return fail(format!("{}: {error}", args[0])),
        };
        for sample in movie.samples.iter().filter(|s| s.track == tix && !s.discardable) {
            let frame = match frames.decode(sample.stored) {
                Ok(frame) => frame,
                Err(error) => return fail(error),
            };
            feed!(&frame);
            if output.full() {
                break;
            }
        }
    } else if oc_avi::is_avi(&data) {
        let movie = match oc_avi::Movie::open(&data) {
            Ok(movie) => movie,
            Err(error) => return fail(format!("{}: {error}", args[0])),
        };
        let track = match movie.video_track() {
            Some(track) => track,
            None => return fail("no video track"),
        };
        if track.codec != oc_avi::Codec::Vp8 {
            return fail(format!(
                "unsupported AVI video codec {} ({}), not VP8",
                track.codec_tag,
                track.codec.name()
            ));
        }
        let tix = match movie.track_index(track.number) {
            Some(i) => i,
            None => return fail("video track missing from track list"),
        };
        for sample in movie.samples.iter().filter(|s| s.track == tix) {
            feed!(sample.data);
            if output.full() {
                break;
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
            if output.full() {
                break;
            }
            pos += size;
        }
    } else {
        return fail("input is neither an MP4, Matroska or AVI file, nor a VP8 IVF stream");
    }
    for frame in decoder.flush() {
        if output.full() {
            break;
        }
        match frame.and_then(|frame| output.write(&frame)) {
            Ok(()) => {}
            Err(error) => return fail(error),
        }
    }
    if let Err(error) = output.finish() {
        return fail(error);
    }

    println!(
        "wrote {} frames ({} bytes) -> {}",
        output.frames(),
        output.bytes(),
        args[1]
    );
    ExitCode::SUCCESS
}
