//! ocav1decode: decode an AV1 stream with oc-av1, through the oc-codecs
//! registry.
//!
//! Accepts a low-overhead `.obu` bitstream, an MP4 file with an `av01`
//! track, a Matroska file with a `V_AV1` track, an AVI file, or an MPEG-TS file,
//! video track, and writes the shown frames as raw planar YUV: one byte per
//! sample at 8 bits, little-endian u16 above 8 bits. Frame order is display
//! order, exactly as the decoder emits it (including `show_existing_frame`
//! replays).

use std::env;
use std::fs;
use std::process::ExitCode;

use oc_cli::output::Output;
use oc_media::Codec;

fn usage() -> ExitCode {
    eprintln!(
        "usage: ocav1decode <input.obu|input.mp4|input.mkv|input.avi|input.ts> <output.yuv> [--frames N]"
    );
    ExitCode::from(2)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("ocav1decode: {message}");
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
    let codec = &oc_codecs::av1::AV1;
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

    if oc_mkv::is_mkv(&data) {
        let movie = match oc_mkv::Movie::open(&data) {
            Ok(movie) => movie,
            Err(error) => return fail(format!("{}: {error}", args[0])),
        };
        let track = match movie.video_track() {
            Some(track) => track.clone(),
            None => return fail("no video track"),
        };
        if track.codec_id != "V_AV1" {
            return fail(format!("video track is {}, not V_AV1", track.codec_id));
        }
        let config = match codec.parse_config(&track.codec_private) {
            Ok(config) => config,
            Err(error) => return fail(error),
        };
        for parameter_set in &config.parameter_sets {
            feed!(parameter_set);
        }
        let tix = match movie.track_index(track.number) {
            Some(i) => i,
            None => {
                eprintln!("video track missing from track list");
                std::process::exit(1);
            }
        };
        let mut frames = match movie.frame_decoder(tix) {
            Ok(frames) => frames,
            Err(error) => return fail(format!("{}: {error}", args[0])),
        };
        for (idx, sample) in movie
            .samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.track == tix && !s.discardable)
        {
            if output.full() {
                break;
            }
            let frame = match frames.decode(sample.stored) {
                Ok(frame) => frame,
                Err(error) => return fail(format!("sample {idx}: {error}")),
            };
            let units = match codec.split(&frame, config.length_size) {
                Some(units) => units,
                None => return fail(format!("sample {idx}: unrecognized AV1 framing")),
            };
            for unit in units {
                feed!(unit);
                if output.full() {
                    break;
                }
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
        if track.codec != oc_avi::Codec::Av1 {
            return fail(format!(
                "unsupported AVI video codec {} ({}), not AV1",
                track.codec_tag,
                track.codec.name()
            ));
        }
        let config = match codec.parse_config(track.extradata) {
            Ok(config) => config,
            Err(error) => return fail(error),
        };
        for parameter_set in &config.parameter_sets {
            feed!(parameter_set.as_slice());
        }
        let tix = match movie.track_index(track.number) {
            Some(i) => i,
            None => return fail("video track missing from track list"),
        };
        for (idx, sample) in movie
            .samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.track == tix)
        {
            if output.full() {
                break;
            }
            let units = match codec.split(sample.data, config.length_size) {
                Some(units) => units,
                None => return fail(format!("sample {idx}: unrecognized AV1 framing")),
            };
            for unit in units {
                feed!(unit);
                if output.full() {
                    break;
                }
            }
        }
    } else if oc_ts::is_ts(&data) {
        let movie = match oc_ts::Movie::open(&data) {
            Ok(movie) => movie,
            Err(error) => return fail(format!("{}: {error}", args[0])),
        };
        let track = match movie.video_track() {
            Some(track) => track,
            None => return fail("no video track"),
        };
        if track.codec != oc_ts::Codec::Av1 {
            return fail(format!("video track is {}, not AV1", track.codec.name()));
        }
        let tix = match movie.track_index(track.pid) {
            Some(i) => i,
            None => return fail("video track missing from track list"),
        };
        for (idx, sample) in movie.track_samples(tix).enumerate() {
            if output.full() {
                break;
            }
            let units = match codec.split(&sample.data, 0) {
                Some(units) => units,
                None => return fail(format!("sample {idx}: unrecognized AV1 framing")),
            };
            for unit in units {
                feed!(unit);
                if output.full() {
                    break;
                }
            }
        }
    } else if data.len() >= 8 && &data[4..8] == b"ftyp" {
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
        if &entry.fourcc != b"av01" && &entry.fourcc != b"AV01" {
            return fail(format!(
                "video track is {}, not av01",
                entry.codec_name()
            ));
        }
        let config = match codec.parse_config(entry.av1_c.as_deref().unwrap_or(&[])) {
            Ok(config) => config,
            Err(error) => return fail(error),
        };
        for parameter_set in &config.parameter_sets {
            feed!(parameter_set);
        }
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
                None => return fail(format!("sample {idx}: unrecognized AV1 framing")),
            };
            for unit in units {
                feed!(unit);
                if output.full() {
                    break;
                }
            }
        }
    } else {
        let units = match codec.split(&data, 0) {
            Some(units) => units,
            None => return fail("unrecognized AV1 framing"),
        };
        for unit in units {
            feed!(unit);
            if output.full() {
                break;
            }
        }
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

    match output.first() {
        Some(first) => eprintln!(
            "{}: {} frame(s) {}x{} {}-bit, {} samples -> {}",
            args[0],
            output.frames(),
            first.width,
            first.height,
            first.bit_depth,
            output.bytes(),
            args[1]
        ),
        None => eprintln!("{}: no frames decoded", args[0]),
    }
    ExitCode::SUCCESS
}
