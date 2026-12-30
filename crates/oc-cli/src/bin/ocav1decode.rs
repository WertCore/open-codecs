//! ocav1decode: decode an AV1 stream with oc-av1, through the oc-codecs
//! registry.
//!
//! Accepts a low-overhead `.obu` bitstream, an MP4 file with an `av01`
//! track, or a Matroska file with a `V_AV1` track,
//! video track, and writes the shown frames as raw planar YUV: one byte per
//! sample at 8 bits, little-endian u16 above 8 bits. Frame order is display
//! order, exactly as the decoder emits it (including `show_existing_frame`
//! replays).

use std::env;
use std::fs;
use std::io::Write;
use std::process::ExitCode;

use oc_media::Frame;

fn usage() -> ExitCode {
    eprintln!("usage: ocav1decode <input.obu|input.mp4|input.mkv> <output.yuv> [--frames N]");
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

    let codec = match oc_codecs::find("av1") {
        Some(codec) => codec,
        None => return fail("the av1 codec is not registered"),
    };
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
        let config = match codec.parse_config(track.codec_private) {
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
        for (idx, sample) in movie
            .samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.track == tix && !s.discardable)
        {
            if frames.len() >= limit {
                break;
            }
            let units = match codec.split(sample.data, config.length_size) {
                Some(units) => units,
                None => return fail(format!("sample {idx}: unrecognized AV1 framing")),
            };
            for unit in units {
                feed!(unit);
                if frames.len() >= limit {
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
            if frames.len() >= limit {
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
                if frames.len() >= limit {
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
            if frames.len() >= limit {
                break;
            }
        }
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
        let (subx, suby) = frame.info.chroma.subsampling();
        let shift_x = subx.trailing_zeros() as usize;
        let shift_y = suby.trailing_zeros() as usize;
        let dims = [
            (frame.info.width, frame.info.height),
            (
                (frame.info.width + (1 << shift_x) - 1) >> shift_x,
                (frame.info.height + (1 << shift_y) - 1) >> shift_y,
            ),
            (
                (frame.info.width + (1 << shift_x) - 1) >> shift_x,
                (frame.info.height + (1 << shift_y) - 1) >> shift_y,
            ),
        ];
        for (component, plane) in [Some(&frame.y), frame.u.as_ref(), frame.v.as_ref()]
            .into_iter()
            .enumerate()
        {
            let Some(plane) = plane else { continue };
            let (pw, ph) = dims[component];
            for row in 0..ph.min(plane.height) {
                let line = &plane.row(row)[..pw.min(plane.stride)];
                if frame.info.bit_depth <= 8 {
                    out.extend(line.iter().map(|&v| v as u8));
                } else {
                    for &v in line {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
    }

    if let Err(error) = fs::write(&args[1], &out).and_then(|_| std::io::stdout().flush()) {
        return fail(format!("{}: {error}", args[1]));
    }
    match frames.first() {
        Some(first) => eprintln!(
            "{}: {} frame(s) {}x{} {}-bit, {} samples -> {}",
            args[0],
            frames.len(),
            first.info.width,
            first.info.height,
            first.info.bit_depth,
            out.len(),
            args[1]
        ),
        None => eprintln!("{}: no frames decoded", args[0]),
    }
    ExitCode::SUCCESS
}
